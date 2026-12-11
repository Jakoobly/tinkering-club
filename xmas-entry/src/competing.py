"""Predict first contact with a model that shares evidence across delivery zones."""

import numpy as np
from scipy.optimize import minimize
from scipy.spatial.distance import cdist
from scipy.special import logsumexp, softmax

from src.airflow import spline_velocity_field
from src.dynamic import dynamic_routes
from src.spatial import NEIGHBOUR_DIRECTION, ROUTE_WIDTH, local_forecast
from src.zones import first_entry


COMPETING_PENALTY = 0.10
COMPETING_WIDTH = 1.5
MEASURED_HEADING_WEIGHT = 0.25

def zone_features(position, velocity, local_velocity, centres, radii, rates, summary):
    offset = centres - position[:, None, :]
    distance = np.linalg.norm(offset, axis=2)
    bearing = offset / np.maximum(distance[:, :, None], 1e-8)
    sideways = bearing[:, :, ::-1] * (-1, 1)
    inward = np.sum(velocity[:, None, :] * bearing, axis=2)
    residual = velocity - local_velocity
    cross = np.sum(residual[:, None, :] * sideways, axis=2)
    radial = np.sum(residual[:, None, :] * bearing, axis=2)
    each = len(radii)
    early = summary[:, each:2 * each]
    clearance = summary[:, 2 * each + 1:3 * each + 1]
    near = summary[:, 3 * each + 1:4 * each + 1]
    relative = np.stack((
        distance - radii, np.log1p(distance), bearing[:, :, 0], bearing[:, :, 1],
        inward, cross, radial, rates[:, :-1], early, clearance, near,
        rates[:, :-1] * np.log1p(distance),
    ), axis=2)
    zone = np.broadcast_to(np.eye(each), (len(position), each, each))
    global_statistics = np.column_stack((
        position, (position**2).sum(axis=1), rates[:, -1], rates[:, -1]**2,
        np.linalg.norm(local_velocity, axis=1), np.linalg.norm(residual, axis=1),
    ))
    shared = np.broadcast_to(global_statistics[:, None, :], (*distance.shape, global_statistics.shape[1]))
    return np.concatenate((relative, zone, shared), axis=2)


def competing_forecast(features, train, test, target, penalty):
    """Share a coefficient vector across zone logits and use no contact as the reference."""
    training = features[train]
    mean = training.mean(axis=(0, 1))
    scale = training.std(axis=(0, 1))
    scale[scale == 0] = 1
    training = (training - mean) / scale
    testing = (features[test] - mean) / scale

    def logits(matrix, parameters):
        scores = matrix @ parameters[1:] + parameters[0]
        return np.column_stack((scores, np.zeros(len(matrix))))

    def objective(parameters):
        scores = logits(training, parameters)
        log_probabilities = scores - logsumexp(scores, axis=1, keepdims=True)
        errors = (np.exp(log_probabilities) - target)[:, :-1]
        value = -(target * log_probabilities).sum() / len(training)
        value += penalty / 2 * (parameters[1:]**2).sum()
        gradient = np.r_[
            errors.sum() / len(training),
            np.einsum("nk,nkf->f", errors, training) / len(training) + penalty * parameters[1:],
        ]
        return value, gradient

    result = minimize(
        objective, np.zeros(training.shape[2] + 1), jac=True, method="L-BFGS-B",
        options={"ftol": 1e-12, "gtol": 1e-8, "maxiter": 300},
    )
    if not result.success:
        raise RuntimeError(f"Competing model fit failed: {result.message}")
    return softmax(logits(testing, result.x), axis=1)


def aligned_neighbours(position, velocity, routes, train, test, target, prior, parallel, cross):
    """Compare neighbours farther along a common streamline than across it."""
    heading = velocity / np.hypot(np.linalg.norm(velocity, axis=1, keepdims=True), 0.3)
    delta = position[test, None, :] - position[None, train, :]
    along = np.sum(delta * heading[test, None, :], axis=2)
    squared = np.sum(delta**2, axis=2)
    distance = along**2 / parallel**2 + (squared - along**2) / cross**2
    distance += cdist(heading[test], heading[train], "sqeuclidean") / 0.45**2
    distance += cdist(routes[test], routes[train], "sqeuclidean") / 0.65**2
    weight = np.exp(-0.5 * distance)
    return (weight @ target + 2 * prior) / (weight.sum(axis=1, keepdims=True) + 2)


def spline_competing_probabilities(position, velocity, centres, radii, covariance, outcomes):
    stationary = first_entry(position, position, centres, radii)
    outside = stationary == len(radii)
    origins, measured = position[outside], velocity[outside]
    labels = outcomes[outside]
    train = labels >= 0
    if not np.any(train):
        raise ValueError("The spline model needs labelled starts outside the delivery zones.")
    identity = np.eye(len(radii) + 1)
    target = identity[labels[train]]
    field = spline_velocity_field(position, velocity)
    estimated = field(origins)
    statistics, routes = dynamic_routes(origins, measured, centres, radii, field, covariance, (14, 8))
    features = zone_features(origins, measured, estimated, centres, radii, routes, statistics)
    prior = competing_forecast(features, train, slice(None), target, COMPETING_PENALTY)
    heading = MEASURED_HEADING_WEIGHT * measured + (1 - MEASURED_HEADING_WEIGHT) * estimated
    probabilities = identity[stationary]
    probabilities[outside] = local_forecast(
        origins, heading, train, slice(None), target, prior, COMPETING_WIDTH, NEIGHBOUR_DIRECTION,
        route_embedding=routes / ROUTE_WIDTH, shrinkage=2,
    )
    return probabilities
