"""Compare mean-reverting motion and smooth vector fields on development cases."""

import numpy as np

from predict import load_inputs, reconstruct
from src.airflow import spline_velocity_field
from src.competing import aligned_neighbours, competing_forecast, zone_features
from src.dynamic import dynamic_routes
from src.flow import flow_features, velocity_field
from src.latent import latent_forecast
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
    outcome_known = stationary < len(radii)
    geom = position_features(position, centres, radii)
    flow, base_routes, _ = flow_features(position, velocity, centres, radii, fleet_position, fleet_velocity)
    base = np.column_stack((geom, flow))
    kernel = velocity_field(fleet_position, fleet_velocity, 0.95)
    spline = spline_velocity_field(fleet_position, fleet_velocity)
    samples = {
        name: dynamic_routes(position, velocity, centres, radii, field, covariance, timescales)
        for name, field, timescales in (
            ("short-memory", kernel, (6, 3)),
            ("long-memory", kernel, (14, 8)),
            ("spline", spline, (14, 8)),
        )
    }
    statistics, spline_routes = samples["spline"]
    estimated = spline(position)
    zone = zone_features(position, velocity, estimated, centres, radii, spline_routes, statistics)
    spline_features = np.column_stack((base, statistics))

    def predict(train, test):
        train = train & ~outcome_known
        labels = target[train]
        baseline = latent_forecast(position, velocity, base, base_routes, train, test, labels, 0.05)
        options = {
            (name, penalty): latent_forecast(
                position, velocity, np.column_stack((base, extra)), routes,
                train, test, labels, penalty,
            )
            for name, (extra, routes) in samples.items()
            for penalty in (0.03, 0.12, 0.30)
        }
        forecasts = {
            "spatial": {"fixed": baseline},
            "dynamic": options,
            "blended": {key: 0.35 * baseline + 0.65 * value for key, value in options.items()},
        }
        forecasts["competing"] = {}
        for penalty in (0.025, 0.10, 0.30):
            prior = competing_forecast(zone, train, test, labels, penalty)
            forecasts["competing"][(penalty, "global")] = prior
            forecasts["competing"][(penalty, "local")] = local_forecast(
                position, velocity, train, test, labels, prior, 1.8, NEIGHBOUR_DIRECTION,
                route_embedding=spline_routes / ROUTE_WIDTH, shrinkage=3,
            )
        forecasts["competing blend"] = {
            key: 0.50 * baseline + 0.50 * value for key, value in forecasts["competing"].items()
        }
        forecasts["denoised heading"] = {}
        priors = {
            "dynamic": multinomial(spline_features[train], labels, spline_features[test], 0.12),
            "competing": competing_forecast(zone, train, test, labels, 0.10),
        }
        for name, prior in priors.items():
            for measured, width in ((0.0, 1.5), (0.25, 1.5), (0.5, 1.5), (0.25, 2.0)):
                heading = measured * velocity + (1 - measured) * estimated
                forecasts["denoised heading"][(name, measured, width)] = local_forecast(
                    position, heading, train, test, labels, prior, width, NEIGHBOUR_DIRECTION,
                    route_embedding=spline_routes / ROUTE_WIDTH, shrinkage=2,
                )
        forecasts["flow aligned"] = {
            (name, parallel, cross): aligned_neighbours(
                position, 0.25 * velocity + 0.75 * estimated, spline_routes,
                train, test, labels, prior, parallel, cross,
            )
            for name, prior in priors.items()
            for parallel, cross in ((2.5, 1.2), (2.5, 1.6), (3.5, 1.2))
        }
        inside_test = outcome_known[test]
        for group in forecasts.values():
            for probabilities in group.values():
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
