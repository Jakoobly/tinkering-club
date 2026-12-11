"""Infer persistent per-sleigh motion from a noisy radar echo."""

import numpy as np
from scipy.spatial.distance import cdist

from src.airflow import affine_velocity_field
from src.flow import flow_features, simulate_flow, velocity_field
from src.spatial import (
    NEIGHBOUR_DIRECTION, NEIGHBOUR_WIDTH, ROUTE_WIDTH, local_forecast, multinomial, position_features,
)
from src.zones import first_entry


LATENT_SEED = 20261212
TURN_SCALES = (0.27, 0.19)
COMBINED_FIELDS = ("turn", "local affine", "echo-corrected")
ENSEMBLE_WIDTH = 1.5


def posterior_motion(reference, measured, covariance, regime, scales):
    """Condition a standard-normal motion prior on the measured velocity."""
    perpendicular = reference[:, ::-1] * (-1, 1)
    if regime == "turn":
        basis = np.stack((reference, perpendicular), axis=2) * scales[:, None, :]
    elif regime == "wind":
        along = (0.27 * reference)[:, :, None]
        wind = np.broadcast_to(0.23 * np.eye(2), (len(reference), 2, 2))
        basis = np.concatenate((along, wind), axis=2)
    else:
        raise ValueError(f"Unknown motion regime {regime!r}.")
    weighted_basis = basis.transpose(0, 2, 1) @ np.linalg.inv(covariance)
    posterior_covariance = np.linalg.inv(np.eye(basis.shape[2]) + weighted_basis @ basis)
    posterior_mean = posterior_covariance @ (weighted_basis @ (measured - reference)[..., None])
    return posterior_mean[..., 0], np.linalg.cholesky(posterior_covariance)


def local_turn_scales(position, fleet_position, fleet_velocity, field, covariance):
    """Estimate intrinsic speed and turn variation after removing radar noise."""
    reference = field(fleet_position)
    speed = np.linalg.norm(reference, axis=1)
    direction = reference / np.maximum(speed[:, None], 0.3)
    basis = np.stack((direction, direction[:, ::-1] * (-1, 1)), axis=1)
    residual = np.sum(basis * (fleet_velocity - reference)[:, None, :], axis=2)
    noise = np.sum((basis @ covariance) * basis, axis=2)
    floor = np.array(TURN_SCALES)**2
    intrinsic = (residual**2 - noise) / np.maximum(speed[:, None], 0.65)**2
    variance = velocity_field(fleet_position, intrinsic, 1.65)(position)
    return np.sqrt(np.clip(0.65 * variance + 0.35 * floor, 0.035**2, 0.55**2))


def route_statistics(
    position, velocity, centres, radii, field, covariance, regime, *, look_ahead=0.65, scales=None,
):
    """Simulate first contacts under persistent speed, turning, or wind differences."""
    reference = field(position)
    if scales is None:
        scales = np.broadcast_to(TURN_SCALES, (len(position), 2))
    mean, factor = posterior_motion(reference, velocity, covariance, regime, scales)
    rng = np.random.default_rng(LATENT_SEED)
    points = rng.standard_normal((16, factor.shape[-1]))
    points = np.concatenate((points, -points))
    samples = mean[:, None, :] + np.einsum("nij,kj->nki", factor, points)
    summaries = []
    probabilities = []
    for start in range(0, len(position), 128):
        indexes = slice(start, start + 128)
        origins = position[indexes]
        draw_count = len(points)
        parameters = samples[indexes].reshape(-1, points.shape[1])
        sampled_scales = np.repeat(scales[indexes], draw_count, axis=0)
        speed = np.clip(1 + sampled_scales[:, :1] * parameters[:, :1], 0.20, 2.2)
        if regime == "turn":
            turn = np.clip(sampled_scales[:, 1:2] * parameters[:, 1:2], -0.75, 0.75)

            def each_sleigh(coordinates):
                current = field(coordinates)
                return speed * current + turn * current[:, ::-1] * (-1, 1)
        else:
            wind = 0.23 * parameters[:, 1:]

            def each_sleigh(coordinates):
                return speed * field(coordinates) + wind

        outcome, minute, clearance = simulate_flow(
            np.repeat(origins, draw_count, axis=0), np.repeat(velocity[indexes], draw_count, axis=0),
            centres, radii, each_sleigh, look_ahead=look_ahead,
        )
        shape = (len(origins), draw_count)
        contact = np.eye(len(radii) + 1)[outcome].reshape(*shape, -1)
        time = minute.reshape(shape)
        closest = clearance.reshape(*shape, -1)
        rates = contact.mean(axis=1)
        early = (contact[:, :, :-1] * (time[:, :, None] <= 20)).mean(axis=1)
        summaries.append(np.column_stack((
            rates[:, :-1], early, time.mean(axis=1), closest.mean(axis=1),
            (closest < 1).mean(axis=1), mean[indexes],
        )))
        probabilities.append(rates)
    return np.concatenate(summaries), np.concatenate(probabilities)


def latent_forecast(position, velocity, features, routes, train, test, target, penalty, *, brier_loss=False):
    """Fit a spatial calibration and weight neighbours by the inferred outcome distribution."""
    prior = multinomial(features[train], target, features[test], penalty, brier_loss=brier_loss)
    return local_forecast(
        position, velocity, train, test, target, prior, NEIGHBOUR_WIDTH, NEIGHBOUR_DIRECTION,
        route_embedding=routes / ROUTE_WIDTH,
    )


def residual_forecast(position, velocity, features, routes, train, test, target, width):
    """Smooth discrepancies from a physical forecast through nearby observed routes."""
    prior = multinomial(features[train], target, features, 0.15, brier_loss=True)
    heading = velocity / np.hypot(np.linalg.norm(velocity, axis=1, keepdims=True), 0.3)
    distance = cdist(position[test], position[train], "sqeuclidean") / width**2
    distance += cdist(heading[test], heading[train], "sqeuclidean") / NEIGHBOUR_DIRECTION**2
    distance += cdist(routes[test], routes[train], "sqeuclidean") / ROUTE_WIDTH**2
    weights = np.exp(-0.5 * distance)
    estimate = prior[test] + (weights @ (target - prior[train])) / (weights.sum(axis=1, keepdims=True) + 2.0)
    estimate = np.maximum(estimate, 0)
    return estimate / estimate.sum(axis=1, keepdims=True)


def physics_destination(probabilities, base_routes, latent_routes, weight):
    """Combine the calibrated arrival chance with conditional route evidence."""
    arrival = probabilities[:, :-1].sum(axis=1, keepdims=True)
    route = (0.65 * base_routes + 0.35 * latent_routes)[:, :-1]
    mass = route.sum(axis=1, keepdims=True)
    # When neither simulation reaches a zone, the calibrated forecast supplies the destination.
    strength = weight * mass
    conditional = route / np.maximum(mass, 1e-12)
    delivered = (1 - strength) * probabilities[:, :-1] + strength * arrival * conditional
    return np.column_stack((delivered, probabilities[:, -1]))


def turning_fields(position, velocity, centres, radii, fleet_position, fleet_velocity, covariance):
    """Simulate the three fixed estimates of the underlying airflow."""
    for name in COMBINED_FIELDS:
        if name == "turn":
            field = velocity_field(fleet_position, fleet_velocity, 0.95)
            look_ahead = 0.65
        else:
            shift = 0.65 if name == "echo-corrected" else 0.0
            field = affine_velocity_field(fleet_position, fleet_velocity, 0.95, echo_shift=shift)
            look_ahead = 0.0 if shift else 0.65
        yield name, route_statistics(
            position, velocity, centres, radii, field, covariance, "turn", look_ahead=look_ahead,
        )


def combine_fields(base_features, fields):
    statistics, probabilities = zip(*(fields[name] for name in COMBINED_FIELDS))
    return np.column_stack((base_features, *statistics)), np.mean(probabilities, axis=0)


def echo_ensemble_probabilities(position, velocity, centres, radii, covariance, outcomes):
    stationary = first_entry(position, position, centres, radii)
    outside = stationary == len(radii)
    origins, measured = position[outside], velocity[outside]
    labels = outcomes[outside]
    train = labels >= 0
    if not np.any(train):
        raise ValueError("The echo ensemble needs labelled starts outside the delivery zones.")
    identity = np.eye(len(radii) + 1)
    target = identity[labels[train]]
    flow, _, _ = flow_features(origins, measured, centres, radii, position, velocity)
    base = np.column_stack((position_features(origins, centres, radii), flow))
    samples = dict(turning_fields(origins, measured, centres, radii, position, velocity, covariance))
    features, routes = combine_fields(base, samples)
    prior = multinomial(features[train], target, features, 0.15)
    probabilities = identity[stationary]
    probabilities[outside] = local_forecast(
        origins, measured, train, slice(None), target, prior, ENSEMBLE_WIDTH, NEIGHBOUR_DIRECTION,
        route_embedding=routes / ROUTE_WIDTH, shrinkage=1,
    )
    return probabilities
