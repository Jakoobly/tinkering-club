"""Compare additional models on the same nested development folds."""

import numpy as np

from predict import load_inputs, reconstruct
from src.candidates import (
    BOOST_DEPTH, BOOST_ROUNDS, CANDIDATES, GRAPH_STRENGTH,
    boosted_forecast, graph_forecast, prepare_candidates, transport_forecast,
)
from src.spatial import (
    NEIGHBOUR_DIRECTION, NEIGHBOUR_WIDTH, ROUTE_PENALTY, ROUTE_WIDTH, local_forecast, multinomial,
)
from src.zones import first_entry
from validation.spatial import nested_folds
from validation.straight import DATA, FOLDS, brier, development_data, paired_difference


def validate():
    split, development, flights, centres, radii, target = development_data()
    fleet, _, _, _ = load_inputs(DATA)
    position, velocity, covariance = reconstruct(fleet, flights)
    stationary = first_entry(position, position, centres, radii)
    outside = stationary == len(radii)
    outside_position, outside_velocity = position[outside], velocity[outside]
    features, routes, graph, transport = prepare_candidates(
        outside_position, outside_velocity, centres, radii, position, velocity, covariance, CANDIDATES
    )
    statistics, transport_routes = transport
    fleet_index = {row["sleigh_id"]: index for index, row in enumerate(fleet)}
    development_index = np.array([fleet_index[row["sleigh_id"]] for row in development])
    development_outside = outside[development_index]
    outside_index = (np.cumsum(outside) - 1)[development_index]
    certain = np.eye(target.shape[1])[stationary[development_index]]

    def predict(train, test):
        train = train & development_outside
        # Integer selectors preserve the order of the development CSV.
        train_rows = outside_index[train]
        test_rows = outside_index[test & development_outside]
        train_labels = target[train]
        prior = multinomial(features[train_rows], train_labels, features, ROUTE_PENALTY)
        spatial = local_forecast(
            outside_position, outside_velocity, train_rows, test_rows, train_labels, prior[test_rows],
            NEIGHBOUR_WIDTH, NEIGHBOUR_DIRECTION, route_embedding=routes / ROUTE_WIDTH,
        )
        forecasts = {
            "spatial": {"fixed": spatial},
            "graph": {
                strength: graph_forecast(graph, prior, train_rows, train_labels, strength)[test_rows]
                for strength in (0.65, 0.8, GRAPH_STRENGTH)
            },
            "boosted": {
                (depth, rounds): boosted_forecast(
                    features, train_rows, test_rows, train_labels, prior, depth, rounds,
                )
                for depth, rounds in ((BOOST_DEPTH, BOOST_ROUNDS), (2, 15), (2, 30))
            },
            "transport": {
                direction: transport_forecast(
                    outside_position, outside_velocity, statistics, transport_routes,
                    train_rows, test_rows, train_labels, direction,
                )
                for direction in (0.3, NEIGHBOUR_DIRECTION, 0.7)
            },
            "raw transport": {"fixed": transport_routes[test_rows]},
        }
        ensemble = {
            model: (spatial + forecasts[model][setting]) / 2
            for model, setting in (
                ("graph", GRAPH_STRENGTH),
                ("boosted", (BOOST_DEPTH, BOOST_ROUNDS)),
                ("transport", NEIGHBOUR_DIRECTION),
            )
        }
        forecasts["ensemble with spatial"] = ensemble
        for options in forecasts.values():
            for setting, probabilities in options.items():
                complete = certain[test].copy()
                complete[development_outside[test]] = probabilities
                options[setting] = complete
        return forecasts

    primary = np.array([int(row["fold"]) for row in split])
    repeat = np.array([int(row["repeat_fold"]) for row in split])
    fixed, tuned, settings = nested_folds(primary, target, predict)
    repeat_fixed, repeat_tuned, _ = nested_folds(repeat, target, predict)

    print("Fixed candidates                                      Primary   Repeat")
    for key, probabilities in fixed.items():
        print(f"{str(key):52} {brier(probabilities, target).mean():.5f}   "
              f"{brier(repeat_fixed[key], target).mean():.5f}")
    baseline = brier(tuned["spatial"], target)
    print("\nNested comparison (primary and repeat, followed by primary folds)")
    for family, probabilities in tuned.items():
        losses = brier(probabilities, target)
        fold_means = " ".join(f"{losses[primary == fold].mean():.5f}" for fold in range(1, FOLDS + 1))
        print(f"{family:24} {losses.mean():.5f}  {brier(repeat_tuned[family], target).mean():.5f} | {fold_means}")
        if family != "spatial":
            print(f"  Selected: {settings[family]}")
            paired_difference(f"  {family} minus spatial", losses - baseline)


if __name__ == "__main__":
    validate()
