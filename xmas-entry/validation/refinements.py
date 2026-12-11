"""Compare trajectory and arrival refinements on development data only."""

import numpy as np

from predict import load_inputs, reconstruct
from src.candidates import transport_forecast
from src.flow import flow_features
from src.refinements import (
    ARRIVAL_PENALTY, TRACK_SCALE, refinement_inputs, split_arrival_forecast, track_forecast,
)
from src.spatial import (
    NEIGHBOUR_DIRECTION, NEIGHBOUR_WIDTH, ROUTE_PENALTY, ROUTE_WIDTH, local_forecast, multinomial,
    position_features,
)
from src.zones import first_entry
from validation.spatial import nested_folds
from validation.straight import DATA, brier, development_data, paired_difference


def main():
    split, development, flights, centres, radii, target = development_data()
    fleet, _, _, _ = load_inputs(DATA)
    fleet_position, fleet_velocity, covariance = reconstruct(fleet, flights)
    position, velocity, _ = reconstruct(development, flights)
    stationary = first_entry(position, position, centres, radii)
    outside = stationary == len(radii)
    geometry = position_features(position, centres, radii)
    flow, base_routes, _ = flow_features(
        position, velocity, centres, radii, fleet_position, fleet_velocity
    )
    base = np.column_stack((geometry, flow))
    features, routes, tracks, arrival = refinement_inputs(
        position, velocity, centres, radii, fleet_position, fleet_velocity, covariance
    )

    def predict(train, test):
        train = np.flatnonzero(train & outside)
        labels = target[train]
        prior = multinomial(base[train], labels, base[test], ROUTE_PENALTY)
        spatial = local_forecast(
            position, velocity, train, test, labels, prior, NEIGHBOUR_WIDTH,
            NEIGHBOUR_DIRECTION, route_embedding=base_routes / ROUTE_WIDTH,
        )
        transport = transport_forecast(
            position, velocity, features, routes, train, test, labels, NEIGHBOUR_DIRECTION
        )
        forecasts = {
            "spatial": {"fixed": spatial},
            "transport": {"fixed": transport},
            "track": {
                scale: track_forecast(position, velocity, features, routes, tracks, train, test, labels, scale)
                for scale in (2.5, TRACK_SCALE, 9.0)
            },
            "split-arrival": {
                penalty: split_arrival_forecast(position, velocity, arrival, routes, train, test, labels, penalty)
                for penalty in (0.015, ARRIVAL_PENALTY, 0.15)
            },
        }
        forecasts["ensemble"] = {
            "track": (transport + forecasts["track"][TRACK_SCALE]) / 2,
            "split-arrival": (transport + forecasts["split-arrival"][ARRIVAL_PENALTY]) / 2,
        }
        inside_test = ~outside[test]
        for options in forecasts.values():
            for probabilities in options.values():
                probabilities[inside_test] = np.eye(target.shape[1])[stationary[test][inside_test]]
        return forecasts

    primary = np.array([int(row["fold"]) for row in split])
    repeat = np.array([int(row["repeat_fold"]) for row in split])
    fixed, tuned, settings = nested_folds(primary, target, predict)
    repeat_fixed, repeat_tuned, _ = nested_folds(repeat, target, predict)

    print("Fixed candidates                         Primary   Repeat")
    for key, probabilities in fixed.items():
        print(f"{str(key):39} {brier(probabilities, target).mean():.5f}   "
              f"{brier(repeat_fixed[key], target).mean():.5f}")
    baseline = brier(tuned["spatial"], target)
    print("\nNested comparison                        Primary   Repeat")
    for family, probabilities in tuned.items():
        losses = brier(probabilities, target)
        print(f"{family:39} {losses.mean():.5f}   {brier(repeat_tuned[family], target).mean():.5f}")
        if family != "spatial":
            print(f"  Selected: {settings[family]}")
            paired_difference(f"  {family} minus spatial", losses - baseline)


if __name__ == "__main__":
    main()
