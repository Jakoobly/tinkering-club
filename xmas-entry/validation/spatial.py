"""Compare spatial candidates without scoring the reserved outcomes."""

import numpy as np

from predict import NOISE_SCALE, load_inputs, reconstruct, sample_velocities, straight_probabilities
from src.flow import flow_features
from src.spatial import (
    NEIGHBOUR_DIRECTION, NEIGHBOUR_PRIOR_WEIGHT, NEIGHBOUR_WIDTH, ROUTE_PENALTY, ROUTE_WIDTH,
    arrival_forecast, feature_sets, local_forecast, multinomial, path_geometry,
)
from src.zones import first_entry
from validation.straight import DATA, FOLDS, brier, development_data, paired_difference


PENALTIES = (0.003, 0.01, 0.05, 0.20)
NEIGHBOURHOODS = ((2.0, 0.30), (2.0, 0.45), (3.0, 0.45), (5.0, 0.45), (5.0, 0.85), (5.0, None))
STRAIGHT_WEIGHTS = (0.10, 0.25)
PRIOR_WEIGHTS = (0.10,)


def validation_candidates(features, position, velocity, target, straight, routes, travel_time,
                          stationary, train, test):
    results = {
        "stationary": {"fixed": np.eye(target.shape[1])[stationary[test]]},
        "straight": {"fixed": straight[test]},
        "flow ensemble": {"fixed": routes[test]},
        "class prior": {"fixed": np.broadcast_to(target[train].mean(axis=0), target[test].shape).copy()},
    }
    for name, matrix in features.items():
        results[name] = {
            penalty: multinomial(matrix[train], target[train], matrix[test], penalty)
            for penalty in PENALTIES
        }
    geometry = results["geometry"][0.05]
    results["local"] = {
        (width, direction): local_forecast(
            position, velocity, train, test, target[train], geometry, width, direction
        )
        for width, direction in NEIGHBOURHOODS
    }
    results["geometry + straight"] = {
        (penalty, weight): (1 - weight) * probabilities + weight * straight[test]
        for penalty, probabilities in results["geometry"].items()
        for weight in STRAIGHT_WEIGHTS
    }
    results["geometry + class prior"] = {
        (penalty, weight): (1 - weight) * probabilities + weight * results["class prior"]["fixed"]
        for penalty, probabilities in results["geometry"].items()
        for weight in PRIOR_WEIGHTS
    }
    results["local + straight"] = {
        (settings, weight): (1 - weight) * probabilities + weight * straight[test]
        for settings, probabilities in results["local"].items()
        for weight in STRAIGHT_WEIGHTS
    }
    results["local + curved"] = {
        (penalty, weight): (1 - weight) * results["curved"][penalty] + weight * results["local"][(2.0, 0.45)]
        for penalty in (0.01, 0.05)
        for weight in (0.25, 0.5, 0.75)
    }
    results["local along routes"] = {
        (width, shrinkage): local_forecast(
            position, velocity, train, test, target[train], results["curved"][ROUTE_PENALTY],
            width, NEIGHBOUR_DIRECTION, route_embedding=routes / ROUTE_WIDTH, shrinkage=shrinkage,
        )
        for width, shrinkage in ((2.0, 1), (2.0, 3), (3.0, 1), (3.0, 3))
    }
    results["local travel time"] = {
        scale: local_forecast(
            position, velocity, train, test, target[train], results["curved"][ROUTE_PENALTY],
            NEIGHBOUR_WIDTH, NEIGHBOUR_DIRECTION,
            route_embedding=np.column_stack((routes / ROUTE_WIDTH, travel_time / scale)),
        )
        for scale in (5, 10)
    }
    results["arrival then zone"] = {
        penalty: arrival_forecast(features["curved"], train, test, target, penalty)
        for penalty in (0.01, 0.05, 0.20)
    }

    outcome = stationary[test]
    inside = outcome < target.shape[1] - 1
    for group in results.values():
        for probabilities in group.values():
            probabilities[inside] = np.eye(target.shape[1])[outcome[inside]]
    return results


def nested_folds(folds, target, predict):
    """Choose settings on inner out-of-fold predictions for each outer training set."""
    fixed = {}
    tuned = {}
    choices = {}
    # Two folds held out together share a training set. Fit it once for both.
    inner = {}
    for first in range(1, FOLDS + 1):
        for second in range(first + 1, FOLDS + 1):
            test = (folds == first) | (folds == second)
            inner[first, second] = predict(~test, test)

    for fold in range(1, FOLDS + 1):
        test = folds == fold
        predictions = predict(~test, test)
        for family, options in predictions.items():
            inner_scores = dict.fromkeys(options, 0.0)
            for validation in range(1, FOLDS + 1):
                if validation == fold:
                    continue
                pair = tuple(sorted((fold, validation)))
                validation_rows = (folds == validation)[(folds == fold) | (folds == validation)]
                for setting, probabilities in inner[pair][family].items():
                    inner_scores[setting] += brier(
                        probabilities[validation_rows], target[folds == validation]
                    ).sum()

            winner = min(inner_scores, key=inner_scores.get)
            choices.setdefault(family, []).append(winner)
            tuned.setdefault(family, np.empty_like(target))[test] = options[winner]
            for setting, probabilities in options.items():
                fixed.setdefault((family, setting), np.empty_like(target))[test] = probabilities
    return fixed, tuned, choices


def validate():
    split, radar, flights, centres, radii, target = development_data()
    position, velocity, covariance = reconstruct(radar, flights)
    stationary = first_entry(position, position, centres, radii)
    straight = straight_probabilities(
        position, velocity, centres, radii, sample_velocities(covariance), NOISE_SCALE
    )
    features = feature_sets(position, velocity, centres, radii, straight)
    fleet, _, _, _ = load_inputs(DATA)
    fleet_position, fleet_velocity, _ = reconstruct(fleet, flights)
    curved, routes, travel_time = flow_features(
        position, velocity, centres, radii, fleet_position, fleet_velocity
    )
    features["curved"] = np.column_stack((features["position"], curved))
    features["geometry + curved"] = np.column_stack((features["geometry"], curved))

    def predict(train, test):
        # Minute-zero arrivals are known from geometry and need no learned probabilities.
        train = train & (stationary == target.shape[1] - 1)
        return validation_candidates(
            features, position, velocity, target, straight, routes, travel_time, stationary, train, test
        )

    folds = np.array([int(row["fold"]) for row in split])
    repeat = np.array([int(row["repeat_fold"]) for row in split])
    fixed, tuned, choices = nested_folds(folds, target, predict)
    repeated_fixed, repeated_tuned, repeated_choices = nested_folds(repeat, target, predict)
    print("Fixed settings (primary and repeat development folds)")
    for key, probabilities in fixed.items():
        print(f"{str(key):48} {brier(probabilities, target).mean():.5f}  "
              f"{brier(repeated_fixed[key], target).mean():.5f}")
    print("\nNested model selection (overall, five folds, repeat)")
    for family, probabilities in tuned.items():
        losses = brier(probabilities, target)
        fold_means = " ".join(f"{losses[folds == k].mean():.5f}" for k in range(1, FOLDS + 1))
        repeat_loss = brier(repeated_tuned[family], target).mean()
        print(f"{family:24} {losses.mean():.5f} | {fold_means} | {repeat_loss:.5f}")
        if len(set(choices[family] + repeated_choices[family])) > 1 or choices[family][0] != "fixed":
            print(f"  Selected: {choices[family]} | Repeat: {repeated_choices[family]}")

    geometry = tuned["geometry"]
    geometry_loss = brier(geometry, target)
    paired_difference("Geometry minus straight", geometry_loss - brier(straight, target))
    paired_difference("Geometry minus position", geometry_loss - brier(tuned["position"], target))
    paired_difference("Local minus geometry", brier(tuned["local"], target) - geometry_loss)
    for candidate in ("curved", "geometry + curved", "local + curved",
                      "local along routes", "local travel time", "arrival then zone"):
        paired_difference(candidate + " minus local", brier(tuned[candidate], target) - brier(tuned["local"], target))
    production = fixed[("local along routes", (NEIGHBOUR_WIDTH, NEIGHBOUR_PRIOR_WEIGHT))]
    production_loss = brier(production, target)
    paired_difference("Selected settings minus straight", production_loss - brier(straight, target))
    paired_difference("Travel-time feature minus selected settings",
                      brier(fixed[("local travel time", 10)], target) - production_loss)
    _, _, _, _, closest_distance = path_geometry(position, velocity, centres)
    hard = first_entry(position, position + 30 * velocity, centres, radii)
    near_miss = (hard == target.shape[1] - 1) & ((closest_distance - radii).min(axis=1) <= 1)
    excessive_none = (stationary == target.shape[1] - 1) & (straight[:, -1] >= 0.9)
    print(f"Near misses ({near_miss.sum()}): straight {brier(straight, target)[near_miss].mean():.5f}"
          f" | geometry {geometry_loss[near_miss].mean():.5f}")
    print(f"No contact on high straight-line predictions ({excessive_none.sum()}): "
          f"straight {straight[excessive_none, -1].mean():.3f} "
          f"| geometry {geometry[excessive_none, -1].mean():.3f} "
          f"| observed {target[excessive_none, -1].mean():.3f}")


if __name__ == "__main__":
    validate()
