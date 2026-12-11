"""Fit delivery probabilities from position, motion, and zone geometry."""

import numpy as np
from scipy.optimize import minimize
from scipy.spatial.distance import cdist
from scipy.special import logsumexp, softmax

from src.flow import flow_features
from src.zones import first_entry


ROUTE_PENALTY = 0.05
NEIGHBOUR_WIDTH = 2.0
NEIGHBOUR_DIRECTION = 0.45
ROUTE_WIDTH = 0.65
NEIGHBOUR_PRIOR_WEIGHT = 3


def position_features(position, centres, radii):
    x, y = position.T
    distance = np.linalg.norm(centres - position[:, None, :], axis=2)
    return np.column_stack((x, y, x * x, x * y, y * y, distance - radii))


def path_geometry(position, velocity, centres):
    offset = centres - position[:, None, :]
    distance = np.linalg.norm(offset, axis=2)
    bearing = np.divide(
        offset, distance[:, :, None], out=np.zeros_like(offset),
        where=distance[:, :, None] > 0,
    )
    approach = np.sum(bearing * velocity[:, None, :], axis=2)
    transverse = bearing[:, :, 0] * velocity[:, 1, None] - bearing[:, :, 1] * velocity[:, 0, None]
    speed_squared = np.sum(velocity**2, axis=1, keepdims=True)
    closest_time = np.divide(
        approach * distance, speed_squared, out=np.zeros_like(approach),
        where=speed_squared > 0,
    ).clip(0, 30)
    closest_distance = np.linalg.norm(
        offset - closest_time[:, :, None] * velocity[:, None, :], axis=2
    )
    return distance, approach, transverse, closest_time, closest_distance


def feature_sets(position, velocity, centres, radii, straight):
    _, approach, transverse, closest_time, closest_distance = path_geometry(
        position, velocity, centres
    )
    speed = np.linalg.norm(velocity, axis=1)
    spatial = position_features(position, centres, radii)
    motion = np.column_stack((velocity, speed, speed**2))
    geometry = np.column_stack((
        approach, transverse, closest_time, closest_distance - radii, straight[:, :-1],
    ))
    return {
        "position": spatial,
        "motion": motion,
        "position+motion": np.column_stack((spatial, motion)),
        "geometry": np.column_stack((spatial, motion, geometry)),
    }


def multinomial(train, target, test, penalty, *, brier_loss=False):
    mean = train.mean(axis=0)
    scale = train.std(axis=0)
    scale[scale == 0] = 1
    train = np.column_stack((np.ones(len(train)), (train - mean) / scale))
    test = np.column_stack((np.ones(len(test)), (test - mean) / scale))

    def objective(parameters):
        weights = parameters.reshape(train.shape[1], target.shape[1])
        logits = train @ weights
        log_probabilities = logits - logsumexp(logits, axis=1, keepdims=True)
        probabilities = np.exp(log_probabilities)
        error = probabilities - target
        if brier_loss:
            loss = np.sum(error**2) / len(train)
            error = 2 * probabilities * (error - np.sum(probabilities * error, axis=1, keepdims=True))
        else:
            loss = -np.sum(target * log_probabilities) / len(train)
        loss += penalty / 2 * np.sum(weights[1:]**2)
        gradient = train.T @ error / len(train)
        gradient[1:] += penalty * weights[1:]
        return loss, gradient.ravel()

    initial = np.zeros(train.shape[1] * target.shape[1])
    fit = minimize(
        objective, initial, jac=True, method="L-BFGS-B",
        options={"ftol": 1e-12, "gtol": 1e-8, "maxiter": 300},
    )
    if not fit.success:
        raise RuntimeError(f"Spatial model fit failed: {fit.message}")
    return softmax(test @ fit.x.reshape(train.shape[1], target.shape[1]), axis=1)


def local_forecast(
    position, velocity, train, test, target, prior, width, direction_width,
    route_embedding=None, shrinkage=3,
):
    """Smooth labelled outcomes by position and direction, with the spatial model as prior."""
    speed = np.linalg.norm(velocity, axis=1)
    # Attenuate direction estimates when motion is comparable to radar noise.
    heading = velocity / np.hypot(speed[:, None], 0.3)
    distance_squared = cdist(position[test], position[train], "sqeuclidean") / width**2
    if direction_width is not None:
        distance_squared += cdist(heading[test], heading[train], "sqeuclidean") / direction_width**2
    if route_embedding is not None:
        distance_squared += cdist(
            route_embedding[test], route_embedding[train], "sqeuclidean"
        )
    weights = np.exp(-0.5 * distance_squared)
    return (weights @ target + shrinkage * prior) / (weights.sum(axis=1, keepdims=True) + shrinkage)


def arrival_forecast(features, train, test, target, penalty):
    """Model the chance of any delivery separately from its destination."""
    deliveries = target[train, :-1]
    arrives = deliveries.sum(axis=1)
    arrival = multinomial(
        features[train], np.column_stack((arrives, 1 - arrives)), features[test], penalty
    )
    destination = multinomial(
        features[train][arrives == 1], deliveries[arrives == 1], features[test], penalty
    )
    return np.column_stack((arrival[:, 0, None] * destination, arrival[:, 1]))


def spatial_probabilities(position, velocity, centres, radii, outcomes):
    """Fit on labelled starts outside the zones and forecast the complete fleet."""
    stationary = first_entry(position, position, centres, radii)
    outside = stationary == len(radii)
    train = (outcomes >= 0) & outside
    identity = np.eye(len(radii) + 1)
    target = identity[outcomes[train]]
    if not len(target):
        raise ValueError("The spatial model needs development outcomes outside the delivery zones.")

    route_features, routes, _ = flow_features(
        position[outside], velocity[outside], centres, radii, position, velocity
    )
    features = np.column_stack((position_features(position[outside], centres, radii), route_features))
    outside_train = train[outside]
    prior = multinomial(features[outside_train], target, features, ROUTE_PENALTY)
    probabilities = identity[stationary]
    probabilities[outside] = local_forecast(
        position[outside], velocity[outside], outside_train, slice(None), target, prior,
        NEIGHBOUR_WIDTH, NEIGHBOUR_DIRECTION, route_embedding=routes / ROUTE_WIDTH,
        shrinkage=NEIGHBOUR_PRIOR_WEIGHT,
    )
    return probabilities
