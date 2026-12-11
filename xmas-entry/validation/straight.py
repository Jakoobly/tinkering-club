"""Compare straight-line forecasts on the fixed development folds only."""

import argparse
import csv
from pathlib import Path
from random import Random

import numpy as np

from predict import (
    HORIZON, NOISE_SCALE, OUTCOMES, coordinates, fit_radar, flight_observations,
    load_inputs, read_rows, reconstruct, sample_velocities, straight_probabilities,
)
from src.holdout import HOLDOUT_IDS
from src.zones import first_entry


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT.parent / "aidaho_xmas26" / "data"
SPLIT = ROOT / "data" / "validation_split.csv"
SEED = 20261210
FOLDS = 5
HOLDOUT = 120
SCALES = (0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def fold_assignments(strata, seed):
    rng = Random(seed)
    assignments = {}
    offset = 0
    for group in strata:
        shuffled = sorted(group)
        rng.shuffle(shuffled)
        for index, sleigh_id in enumerate(shuffled, start=offset):
            assignments[sleigh_id] = 1 + index % FOLDS
        offset += len(group)
    return assignments


def create_split():
    rows = read_rows(DATA / "calibration.csv")
    strata = [
        sorted(row["sleigh_id"] for row in rows if row["destination"] == name)
        for name in OUTCOMES
    ]
    # Allocate the exact holdout size using class quotas and their largest remainders.
    quotas = [divmod(HOLDOUT * len(group), len(rows)) for group in strata]
    sizes = [size for size, _ in quotas]
    remainder_order = sorted(range(len(strata)), key=lambda index: -quotas[index][1])
    for index in remainder_order[:HOLDOUT - sum(sizes)]:
        sizes[index] += 1

    rng = Random(SEED)
    development = []
    holdout = []
    for group, size in zip(strata, sizes):
        rng.shuffle(group)
        holdout.extend(group[:size])
        development.append(group[size:])

    primary = fold_assignments(development, SEED + 1)
    repeat = fold_assignments(development, SEED + 2)
    with SPLIT.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["sleigh_id", "split", "fold", "repeat_fold"])
        for sleigh_id in sorted(primary.keys() | set(holdout)):
            if sleigh_id in primary:
                writer.writerow([sleigh_id, "development", primary[sleigh_id], repeat[sleigh_id]])
            else:
                writer.writerow([sleigh_id, "holdout", "", ""])


def compare_radar(flights):
    velocity, displacement = flight_observations(flights)
    print("Leave-one-flight-out      Velocity RMSE (km/min)    Mean angle (deg)")
    for method in ("origin", "affine", "huber"):
        estimates = []
        for index in range(len(flights)):
            train = np.arange(len(flights)) != index
            lag, bias = fit_radar(velocity[train], displacement[train], method)
            estimates.append((displacement[index] - bias) / lag)
        estimates = np.asarray(estimates)
        rmse = np.sqrt(np.mean(np.sum((estimates - velocity)**2, axis=1)))
        cross = estimates[:, 0] * velocity[:, 1] - estimates[:, 1] * velocity[:, 0]
        dot = np.sum(estimates * velocity, axis=1)
        angle = np.degrees(np.arctan2(np.abs(cross), dot)).mean()
        print(f"{method:26} {rmse:10.4f}                  {angle:10.3f}")

    lag, bias = fit_radar(velocity, displacement)
    median_error = np.median(np.linalg.norm(displacement - bias - lag * velocity, axis=1))
    max_echo = np.linalg.norm(displacement, axis=1).max()
    print(f"Radar lag {lag:.5f} min | Median residual {median_error:.5f} km | "
          f"Largest test echo {max_echo:.5f} km")
    return median_error, max_echo


def brier(probabilities, target):
    return np.sum((probabilities - target)**2, axis=1)


def paired_difference(name, difference):
    rng = np.random.default_rng(SEED)
    bootstrap = rng.choice(difference, size=(10000, len(difference))).mean(axis=1)
    low, high = np.quantile(bootstrap, [0.025, 0.975])
    print(f"{name}: {difference.mean():.5f} "
          f"(paired bootstrap 95% interval [{low:.5f}, {high:.5f}])")


def compare_folds(folds, stationary, target, candidates):
    prior = np.empty_like(target)
    tuned = np.empty(len(target))
    chosen = []
    for fold in range(1, FOLDS + 1):
        test = folds == fold
        train = ~test
        prior[test] = target[train].mean(axis=0)
        best = candidates[:, train].mean(axis=1).argmin()
        chosen.append(SCALES[best])
        tuned[test] = candidates[best, test]
    inside = stationary != len(OUTCOMES) - 1
    prior[inside] = np.eye(len(OUTCOMES))[stationary[inside]]
    return brier(prior, target), tuned, chosen


def development_data():
    assignments = read_rows(SPLIT)
    if {row["sleigh_id"] for row in assignments if row["split"] == "holdout"} != HOLDOUT_IDS:
        raise ValueError("The fixed split and the offline runner's reserved IDs differ.")
    split = [row for row in assignments if row["split"] == "development"]
    development_ids = {row["sleigh_id"] for row in split}
    labels = {
        row["sleigh_id"]: row["destination"] for row in read_rows(DATA / "calibration.csv")
        if row["sleigh_id"] in development_ids
    }
    radar, flights, centres, radii = load_inputs(DATA)
    radar_by_id = {row["sleigh_id"]: row for row in radar}
    development = [radar_by_id[row["sleigh_id"]] for row in split]
    target = np.eye(len(OUTCOMES))[
        [OUTCOMES.index(labels[row["sleigh_id"]]) for row in split]
    ]
    return split, development, flights, centres, radii, target


def validate():
    split, development, flights, centres, radii, target = development_data()
    position, velocity, covariance = reconstruct(development, flights)
    weak_limit, large_limit = compare_radar(flights)
    stationary = first_entry(position, position, centres, radii)
    hard = first_entry(position, position + HORIZON * velocity, centres, radii)
    identity = np.eye(len(OUTCOMES))
    uniform = np.full_like(target, 1 / len(OUTCOMES))
    inside = stationary != len(OUTCOMES) - 1
    uniform[inside] = identity[stationary[inside]]
    noise = sample_velocities(covariance)
    predictions = [
        straight_probabilities(position, velocity, centres, radii, noise, scale)
        for scale in SCALES
    ]
    candidates = np.array([brier(probabilities, target) for probabilities in predictions])
    results = {
        "Uniform outside zones": brier(uniform, target),
        "Stationary starter": brier(identity[stationary], target),
        "Hard straight-line": brier(identity[hard], target),
        **{f"Straight-line x{scale:g}": losses for scale, losses in zip(SCALES, candidates)},
    }
    folds = np.array([int(row["fold"]) for row in split])
    repeat = np.array([int(row["repeat_fold"]) for row in split])
    prior, tuned, chosen = compare_folds(folds, stationary, target, candidates)
    repeated_prior, repeated_tuned, repeated_chosen = compare_folds(
        repeat, stationary, target, candidates
    )
    results.update({"Fold class prior": prior, "Fold-tuned straight-line": tuned})

    print(f"\nDevelopment Brier ({len(split)} sleighs), followed by fold scores")
    for name, losses in results.items():
        fold_means = " ".join(f"{losses[folds == k].mean():.5f}" for k in range(1, FOLDS + 1))
        print(f"{name:26} {losses.mean():.5f}   {fold_means}")
    best_scale = SCALES[candidates.mean(axis=1).argmin()]
    print(f"Best development scale: {best_scale:g} | Primary fold choices: {chosen}")
    print(f"Repeat choices: {repeated_chosen} | Tuned Brier {repeated_tuned.mean():.5f} "
          f"| Prior Brier {repeated_prior.mean():.5f}")

    displacement = position - coordinates(development, ("echo_x", "echo_y"))
    echo_distances = np.linalg.norm(displacement, axis=1)
    forecast = results[f"Straight-line x{NOISE_SCALE:g}"]
    paired_difference("Fold-tuned straight-line minus stationary", tuned - results["Stationary starter"])
    ranked = candidates.mean(axis=1).argsort()
    best, second = ranked[:2]
    paired_difference(f"Scale {SCALES[best]:g} minus {SCALES[second]:g}",
                      candidates[best] - candidates[second])

    relative = centres - position[:, None, :]
    speed_squared = np.sum(velocity**2, axis=1)
    closest_time = np.divide(
        np.sum(relative * velocity[:, None, :], axis=2), speed_squared[:, None],
        out=np.zeros(relative.shape[:2]), where=speed_squared[:, None] > 0,
    ).clip(0, HORIZON)
    clearance = np.linalg.norm(relative - closest_time[:, :, None] * velocity[:, None, :], axis=2)
    missed = hard == len(OUTCOMES) - 1

    print("\nGroup                      Count     Hard straight-line    Probabilistic")
    groups = {
        **{name: target[:, index] == 1 for index, name in enumerate(OUTCOMES)},
        "Weak echo": echo_distances <= weak_limit,
        "Beyond test-flight range": echo_distances > large_limit,
        "Near miss (within 1 km)": missed & ((clearance - radii).min(axis=1) <= 1),
    }
    for name, group in groups.items():
        count = np.count_nonzero(group)
        if count:
            print(f"{name:26} {count:5d}     {results['Hard straight-line'][group].mean():10.5f}"
                  f"             {forecast[group].mean():10.5f}")

    print("\nOutside zones              Count        Mean p_none       Observed none")
    p_none = predictions[SCALES.index(NOISE_SCALE)][:, -1]
    for low, high in ((0, 0.5), (0.5, 0.75), (0.75, 0.9), (0.9, np.inf)):
        group = ~inside & (p_none >= low) & (p_none < high)
        if np.any(group):
            interval = f"[{low:g}, {high:g})" if np.isfinite(high) else f"[{low:g}, 1]"
            print(f"{interval:26} {group.sum():5d}     {p_none[group].mean():10.5f}"
                  f"             {target[group, -1].mean():10.5f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--create-split", action="store_true", help="save the fixed ID assignments")
    if parser.parse_args().create_split:
        create_split()
    validate()
