"""Use trajectory alignment or separate arrival and destination probabilities."""

import numpy as np

from src.candidates import prepare_candidates
from src.flow import STEP, velocity_field
from src.spatial import (
    NEIGHBOUR_DIRECTION, NEIGHBOUR_WIDTH, ROUTE_PENALTY, ROUTE_WIDTH, local_forecast, multinomial,
)
from src.zones import first_entry


TRACK_SCALE = 5.0
ARRIVAL_PENALTY = 0.05


def project_tracks(position, fleet_position, fleet_velocity):
    """Record comparable future positions on the same estimated flow."""
    field = velocity_field(fleet_position, fleet_velocity, 0.95)
    current = position.copy()
    projections = []
    for step in range(1, round(7 / STEP) + 1):
        midpoint = current + (STEP / 2 + 0.65) * field(current)
        current += STEP * field(midpoint)
        if step in (round(3 / STEP), round(7 / STEP)):
            projections.append(current.copy())
    return np.column_stack(projections)


def refinement_inputs(position, velocity, centres, radii, fleet_position, fleet_velocity, covariance):
    _, _, _, (features, routes) = prepare_candidates(
        position, velocity, centres, radii, fleet_position, fleet_velocity, covariance, ("transport",)
    )
    projections = project_tracks(position, fleet_position, fleet_velocity)

    # Pool distance and approach evidence across basins while keeping the zone-specific features.
    destination = routes[:, :-1] + 0.01
    destination /= destination.sum(axis=1, keepdims=True)
    offset = centres - position[:, None, :]
    distance = np.linalg.norm(offset, axis=2)
    radial_speed = np.sum(offset * velocity[:, None, :], axis=2) / np.maximum(distance, 1e-8)
    expected_distance = (destination * (distance - radii)).sum(axis=1)
    expected_approach = (destination * radial_speed).sum(axis=1)
    arrival_features = np.column_stack((
        features, expected_distance, expected_distance**2, expected_approach,
        destination[:, :-1] * expected_distance[:, None],
    ))
    return features, routes, projections, arrival_features


def track_forecast(position, velocity, features, routes, tracks, train, test, target, track_scale):
    prior = multinomial(features[train], target, features[test], ROUTE_PENALTY)
    embedding = np.column_stack((routes / ROUTE_WIDTH, tracks / track_scale))
    return local_forecast(
        position, velocity, train, test, target, prior, NEIGHBOUR_WIDTH, NEIGHBOUR_DIRECTION,
        route_embedding=embedding,
    )


def split_arrival_forecast(position, velocity, features, routes, train, test, target, penalty):
    """Model the chance of arrival and its conditional destination separately."""
    arrivals = target[:, :-1].sum(axis=1)
    flags = np.column_stack((arrivals, 1 - arrivals))
    arrival_prior = multinomial(features[train], flags, features[test], penalty)
    arrival = local_forecast(
        position, velocity, train, test, flags, arrival_prior, NEIGHBOUR_WIDTH, NEIGHBOUR_DIRECTION,
        route_embedding=routes / ROUTE_WIDTH,
    )

    delivering = arrivals == 1
    delivered_rows = train[delivering]
    destinations = target[delivering, :-1]
    destination_prior = multinomial(features[delivered_rows], destinations, features[test], penalty)
    conditional_routes = routes[:, :-1] + 0.01
    conditional_routes /= conditional_routes.sum(axis=1, keepdims=True)
    destination = local_forecast(
        position, velocity, delivered_rows, test, destinations, destination_prior,
        NEIGHBOUR_WIDTH, NEIGHBOUR_DIRECTION, route_embedding=conditional_routes / ROUTE_WIDTH,
    )
    return np.column_stack((arrival[:, 0, None] * destination, arrival[:, 1]))


def refined_probabilities(position, velocity, centres, radii, covariance, outcomes, name):
    stationary = first_entry(position, position, centres, radii)
    outside = stationary == len(radii)
    origins, measured = position[outside], velocity[outside]
    labels = outcomes[outside]
    train = np.flatnonzero(labels >= 0)
    if not len(train):
        raise ValueError("The refined model needs labelled starts outside the delivery zones.")
    identity = np.eye(len(radii) + 1)
    target = identity[labels[train]]
    features, routes, tracks, arrival = refinement_inputs(
        origins, measured, centres, radii, position, velocity, covariance
    )
    if name == "track":
        prediction = track_forecast(
            origins, measured, features, routes, tracks, train, slice(None), target, TRACK_SCALE
        )
    elif name == "split-arrival":
        prediction = split_arrival_forecast(
            origins, measured, arrival, routes, train, slice(None), target, ARRIVAL_PENALTY
        )
    else:
        raise ValueError(f"Unknown refined model {name!r}.")
    probabilities = identity[stationary]
    probabilities[outside] = prediction
    return probabilities
