"""Compare echo-conditioned dynamics on the fixed development splits."""

import numpy as np

from predict import load_inputs, reconstruct
from src.flow import flow_features, velocity_field
from src.latent import (
    COMBINED_FIELDS, ENSEMBLE_WIDTH, combine_fields, latent_forecast, local_turn_scales,
    physics_destination, residual_forecast, route_statistics, turning_fields,
)
from src.refinements import TRACK_SCALE, project_tracks, track_forecast
from src.spatial import NEIGHBOUR_DIRECTION, ROUTE_WIDTH, local_forecast, multinomial, position_features
from src.zones import first_entry
from validation.spatial import nested_folds
from validation.straight import DATA, brier, development_data, paired_difference


def main():
    split, development, flights, centres, radii, target = development_data()
    fleet, _, _, _ = load_inputs(DATA)
    position, velocity, covariance = reconstruct(development, flights)
    fleet_position, fleet_velocity, _ = reconstruct(fleet, flights)
    stationary = first_entry(position, position, centres, radii)
    outside = stationary == len(radii)
    flow, base_routes, _ = flow_features(position, velocity, centres, radii, fleet_position, fleet_velocity)
    base = np.column_stack((position_features(position, centres, radii), flow))
    field = velocity_field(fleet_position, fleet_velocity, 0.95)
    samples = dict(turning_fields(
        position, velocity, centres, radii, fleet_position, fleet_velocity, covariance,
    ))
    samples["wind"] = route_statistics(position, velocity, centres, radii, field, covariance, "wind")
    samples["local spread"] = route_statistics(
        position, velocity, centres, radii, field, covariance, "turn",
        scales=local_turn_scales(position, fleet_position, fleet_velocity, field, covariance),
    )
    variants = {name: (np.column_stack((base, stats)), rates) for name, (stats, rates) in samples.items()}
    variants["combined"] = combine_fields(base, samples)
    projections = project_tracks(position, fleet_position, fleet_velocity)

    def predict(train, test):
        labels = target[train & outside]
        train = train & outside
        forecasts = {"spatial": {"fixed": latent_forecast(
            position, velocity, base, base_routes, train, test, labels, 0.05
        )}}
        for name, (features, routes) in variants.items():
            forecasts[f"{name} raw"] = {"fixed": routes[test].copy()}
            forecasts[name] = {
                penalty: latent_forecast(position, velocity, features, routes, train, test, labels, penalty)
                for penalty in (0.05, 0.15, 0.35)
            }
        forecasts["physics destination"] = {
            (name, weight): physics_destination(
                forecasts[name][0.15], base_routes[test], variants[name][1][test], weight
            )
            for name in COMBINED_FIELDS
            for weight in (0.35, 0.65)
        }
        forecasts["Brier calibration"] = {
            (name, penalty): latent_forecast(
                position, velocity, *variants[name], train, test, labels, penalty, brier_loss=True
            )
            for name in ("turn", "echo-corrected", "combined")
            for penalty in (0.03, 0.10, 0.25)
        }
        forecasts["residual correction"] = {
            (name, width): residual_forecast(
                position, velocity, *variants[name], train, test, labels, width
            )
            for name in ("turn", "combined")
            for width in (2.0, 3.5, 5.0)
        }
        forecasts["adaptive local"] = {}
        for name in ("turn", "echo-corrected", "combined"):
            features, routes = variants[name]
            prior = multinomial(features[train], labels, features[test], 0.15)
            for width, shrinkage, future in ((1.5, 1, False), (2.5, 1, False), (3.5, 3, False),
                                             (2.0, 3, True), (2.5, 1, True), (3.0, 1, True)):
                embedding = routes / ROUTE_WIDTH
                if future:
                    embedding = np.column_stack((embedding, projections / TRACK_SCALE))
                forecasts["adaptive local"][(name, width, shrinkage, future)] = local_forecast(
                    position, velocity, train, test, labels, prior, width, NEIGHBOUR_DIRECTION,
                    route_embedding=embedding, shrinkage=shrinkage,
                )
        forecasts["short spatial kernel"] = {}
        for name in ("echo-corrected", "local spread", "combined"):
            features, routes = variants[name]
            prior = multinomial(features[train], labels, features[test], 0.15)
            for width in (1.0, ENSEMBLE_WIDTH, 2.0):
                forecasts["short spatial kernel"][(name, width)] = local_forecast(
                    position, velocity, train, test, labels, prior, width, NEIGHBOUR_DIRECTION,
                    route_embedding=routes / ROUTE_WIDTH, shrinkage=1,
                )
        turn, rates = variants["turn"]
        tracks = track_forecast(
            position, velocity, turn, rates, projections, train, test, labels, TRACK_SCALE
        )
        forecasts["mixture"] = {
            weight: weight * forecasts["combined"][0.15] + (1 - weight) * tracks
            for weight in (0.25, 0.5, 0.75)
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
            if family in ("adaptive local", "short spatial kernel", "mixture", "combined"):
                paired_difference(
                    f"  {family} minus spatial (repeat)",
                    brier(repeat_tuned[family], target) - brier(repeat_tuned["spatial"], target),
                )
    key = ("short spatial kernel", ("combined", ENSEMBLE_WIDTH))
    for label, results in (("primary", fixed), ("repeat", repeat_fixed)):
        paired_difference(
            "Fixed combined field, 1.5 km minus spatial (" + label + ")",
            brier(results[key], target) - brier(results[("spatial", "fixed")], target),
        )


if __name__ == "__main__":
    main()
