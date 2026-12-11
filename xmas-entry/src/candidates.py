"""Alternative delivery models that fit the official NumPy and SciPy runtime."""

import numpy as np
from scipy.sparse import csr_matrix, diags
from scipy.spatial import cKDTree
from scipy.special import softmax

from src.flow import flow_features, simulate_flow, velocity_field
from src.spatial import (
    NEIGHBOUR_DIRECTION, NEIGHBOUR_WIDTH, ROUTE_PENALTY, ROUTE_WIDTH,
    local_forecast, multinomial, position_features,
)
from src.zones import first_entry


CANDIDATES = ("graph", "boosted", "transport")
SAMPLE_SEED = 20261211
GRAPH_STRENGTH = 0.93
BOOST_DEPTH, BOOST_ROUNDS = 1, 25


def graph_weights(position, velocity, routes):
    """Build a sparse graph across labelled and unlabelled radar positions."""
    speed = np.linalg.norm(velocity, axis=1, keepdims=True)
    heading = velocity / np.hypot(speed, 0.3)
    geometry = np.column_stack((position / 1.6, heading / 0.45, routes / 0.65))
    ranks = np.arange(1, min(49, len(position)) + 1)
    distance, neighbours = cKDTree(geometry).query(geometry, k=ranks)
    rows = np.broadcast_to(np.arange(len(position))[:, None], neighbours.shape)
    weights = np.where(rows == neighbours, 0, np.exp(-0.5 * (distance / 0.8)**2))
    graph = csr_matrix((weights.ravel(), (rows.ravel(), neighbours.ravel())), shape=(len(rows), len(rows)))
    graph = graph.maximum(graph.T)
    total = np.asarray(graph.sum(axis=1)).ravel()
    empty = total == 0
    if np.any(empty):
        graph += diags(empty.astype(float), format="csr")
    return graph.multiply((1 / np.where(empty, 1, total))[:, None]).tocsr()


def graph_forecast(graph, prior, train, outcomes, strength):
    prediction = prior.copy()
    for _ in range(32):
        prediction[train] = outcomes
        prediction = (1 - strength) * prior + strength * (graph @ prediction)
    return prediction


def fit_correction_tree(features, gradient, curvature, depth, min_leaf=16):
    """Fit a shallow Newton tree with shared splits for all outcome logits."""
    ridge = 2.0
    gradient_total = gradient.sum(axis=0)
    curvature_total = curvature.sum(axis=0)
    value = gradient_total / (curvature_total + ridge)
    if depth == 0 or len(features) < 2 * min_leaf:
        return value

    order = np.argsort(features, axis=0, kind="stable")
    values = np.take_along_axis(features, order, axis=0)
    gradient_left = np.cumsum(gradient[order], axis=0)
    curvature_left = np.cumsum(curvature[order], axis=0)
    gains = (
        gradient_left**2 / (curvature_left + ridge)
        + (gradient_total - gradient_left)**2 / (curvature_total - curvature_left + ridge)
        - gradient_total**2 / (curvature_total + ridge)
    ).sum(axis=2)
    gains[-1] = -np.inf
    gains[:-1] = np.where(values[:-1] < values[1:], gains[:-1], -np.inf)
    gains[:min_leaf - 1] = -np.inf
    gains[len(features) - min_leaf:] = -np.inf
    index, column = np.unravel_index(gains.argmax(), gains.shape)
    if gains[index, column] <= 0:
        return value

    threshold = (values[index, column] + values[index + 1, column]) / 2
    left = features[:, column] <= threshold
    children = [
        fit_correction_tree(features[side], gradient[side], curvature[side], depth - 1, min_leaf)
        for side in (left, ~left)
    ]
    return column, threshold, *children


def tree_values(tree, features):
    if isinstance(tree, np.ndarray):
        return np.broadcast_to(tree, (len(features), len(tree)))
    column, threshold, left_tree, right_tree = tree
    left = features[:, column] <= threshold
    values = np.empty((len(features), 4))
    values[left] = tree_values(left_tree, features[left])
    values[~left] = tree_values(right_tree, features[~left])
    return values


def boosted_forecast(features, train, test, outcomes, prior, depth, rounds):
    """Learn nonlinear corrections to the initial route probabilities."""
    train_features, test_features = features[train], features[test]
    train_logits = np.log(np.maximum(prior[train], 1e-10))
    test_logits = np.log(np.maximum(prior[test], 1e-10))
    for _ in range(rounds):
        probabilities = softmax(train_logits, axis=1)
        tree = fit_correction_tree(
            train_features, outcomes - probabilities, probabilities * (1 - probabilities), depth
        )
        train_logits += 0.12 * tree_values(tree, train_features)
        test_logits += 0.12 * tree_values(tree, test_features)
    return softmax(test_logits, axis=1)


def stochastic_transport(position, velocity, centres, radii, fleet_position, fleet_velocity, covariance):
    """Sample curved trajectories with coherent wind and variable speed."""
    rng = np.random.default_rng(SAMPLE_SEED)
    independent = rng.standard_normal((16, 3))
    draws = np.concatenate((independent, -independent))
    drift = draws[:, :2] @ np.linalg.cholesky(covariance).T
    speed_scale = np.exp(0.25 * draws[:, 2, None])
    fields = [velocity_field(fleet_position, fleet_velocity, bandwidth) for bandwidth in (0.75, 1.15)]
    features = []
    rates = []
    for start in range(0, len(position), 128):
        origins = position[start:start + 128]
        measured = velocity[start:start + 128]
        ensemble = [
            simulate_flow(
                np.repeat(origins, len(draws), axis=0), np.repeat(measured, len(draws), axis=0),
                centres, radii, field, look_ahead=0.65, persistence=0.25,
                drift=np.tile(drift, (len(origins), 1)),
                speed_scale=np.tile(speed_scale, (len(origins), 1)),
            )
            for field in fields
        ]
        contacts, times, clearance = map(np.stack, zip(*ensemble))
        shape = (len(fields), len(origins), len(draws))
        by_outcome = np.eye(len(radii) + 1)[contacts].reshape((*shape, len(radii) + 1))
        contact_rates = by_outcome.mean(axis=(0, 2))
        rates.append(contact_rates)
        mean_time = times.reshape(shape).mean(axis=(0, 2))
        mean_clearance = clearance.reshape((*shape, len(radii))).mean(axis=(0, 2))
        features.append(np.column_stack((contact_rates[:, :-1], mean_time, mean_clearance)))
    return np.concatenate(features), np.concatenate(rates)


def prepare_candidates(position, velocity, centres, radii, fleet_position, fleet_velocity, covariance, names):
    flow, routes, _ = flow_features(position, velocity, centres, radii, fleet_position, fleet_velocity)
    spatial = position_features(position, centres, radii)
    features = np.column_stack((spatial, flow))
    graph = graph_weights(position, velocity, routes) if "graph" in names else None
    transport = None
    if "transport" in names:
        statistics, transport_routes = stochastic_transport(
            position, velocity, centres, radii, fleet_position, fleet_velocity, covariance
        )
        transport = np.column_stack((features, statistics)), transport_routes
    return features, routes, graph, transport


def transport_forecast(position, velocity, features, routes, train, test, outcomes, direction_width):
    prior = multinomial(features[train], outcomes, features[test], ROUTE_PENALTY)
    return local_forecast(
        position, velocity, train, test, outcomes, prior, NEIGHBOUR_WIDTH, direction_width,
        route_embedding=routes / ROUTE_WIDTH,
    )


def candidate_probabilities(position, velocity, centres, radii, covariance, outcomes, name):
    if name not in CANDIDATES:
        raise ValueError(f"Unknown candidate model {name!r}.")
    stationary = first_entry(position, position, centres, radii)
    outside = stationary == len(radii)
    query_position, query_velocity = position[outside], velocity[outside]
    train = outcomes[outside] >= 0
    identity = np.eye(len(radii) + 1)
    target = identity[outcomes[outside][train]]
    if not len(target):
        raise ValueError("The candidate models need development outcomes outside the delivery zones.")
    features, _, graph, transport = prepare_candidates(
        query_position, query_velocity, centres, radii, position, velocity, covariance, (name,)
    )
    if name == "transport":
        statistics, routes = transport
        outside_probabilities = transport_forecast(
            query_position, query_velocity, statistics, routes, train, slice(None), target, NEIGHBOUR_DIRECTION
        )
    else:
        prior = multinomial(features[train], target, features, ROUTE_PENALTY)
        if name == "graph":
            outside_probabilities = graph_forecast(graph, prior, train, target, GRAPH_STRENGTH)
        else:
            outside_probabilities = boosted_forecast(
                features, train, slice(None), target, prior, depth=BOOST_DEPTH, rounds=BOOST_ROUNDS
            )
    probabilities = identity[stationary]
    probabilities[outside] = outside_probabilities
    return probabilities
