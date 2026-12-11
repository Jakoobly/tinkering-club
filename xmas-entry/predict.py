"""Predict the first delivery zone reached in the next 30 minutes."""

import argparse
import csv
from pathlib import Path

import numpy as np

from src.holdout import HOLDOUT_IDS
from src.zones import first_entry


OUTCOMES = ("candlewick", "firhaven", "starfall", "none")
HORIZON = 30
SIMULATION_SEED = 20261210
SAMPLES = 2048
BLOCK_SIZE = 64
NOISE_SCALE = 4.0
POSITION = ("x", "y")
ECHO = ("echo_x", "echo_y")


def read_rows(path):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def coordinates(rows, fields):
    return np.array([[float(row[field]) for field in fields] for row in rows])


def load_inputs(data_dir):
    radar = sorted(read_rows(data_dir / "radar.csv"), key=lambda row: row["sleigh_id"])
    flights = read_rows(data_dir / "test_flights.csv")
    zones = {row["zone_id"]: row for row in read_rows(data_dir / "delivery_zones.csv")}
    ordered_zones = [zones[name] for name in OUTCOMES[:-1]]
    centres = coordinates(ordered_zones, POSITION)
    radii = coordinates(ordered_zones, ("radius",)).ravel()
    return radar, flights, centres, radii


def fit_radar(velocity, displacement, method="origin"):
    """Fit the same lag on both axes with an optional 2D intercept or Huber weights."""
    bias = np.zeros(2)
    if method == "affine":
        centred_velocity = velocity - velocity.mean(axis=0)
        centred_displacement = displacement - displacement.mean(axis=0)
        lag = np.sum(centred_velocity * centred_displacement) / np.sum(centred_velocity**2)
        return lag, displacement.mean(axis=0) - lag * velocity.mean(axis=0)

    products = np.sum(velocity * displacement, axis=1)
    squared_speeds = np.sum(velocity**2, axis=1)
    lag = products.sum() / squared_speeds.sum()
    if method == "huber":
        for _ in range(20):
            errors = np.linalg.norm(displacement - lag * velocity, axis=1)
            cutoff = 1.5 * np.median(errors)
            if cutoff == 0:
                break
            weights = cutoff / np.maximum(errors, cutoff)
            lag = np.sum(weights * products) / np.sum(weights * squared_speeds)
    return lag, bias


def flight_observations(flights):
    velocity = coordinates(flights, ("v_x", "v_y"))
    displacement = coordinates(flights, POSITION) - coordinates(flights, ECHO)
    return velocity, displacement


def reconstruct(radar, flights):
    flight_velocity, flight_displacement = flight_observations(flights)
    lag, bias = fit_radar(flight_velocity, flight_displacement)
    residuals = flight_displacement - bias - lag * flight_velocity

    position = coordinates(radar, POSITION)
    displacement = position - coordinates(radar, ECHO)
    velocity = (displacement - bias) / lag
    covariance = np.cov(residuals, rowvar=False) / lag**2
    return position, velocity, covariance


def sample_velocities(covariance):
    rng = np.random.default_rng(SIMULATION_SEED)
    half = rng.standard_normal((SAMPLES // 2, 2)) @ np.linalg.cholesky(covariance).T
    return np.concatenate((half, -half))


def straight_probabilities(position, velocity, centres, radii, noise, scale):
    """Estimate contact probabilities with shared draws in bounded-size blocks."""
    classes = np.arange(len(OUTCOMES))
    stationary = first_entry(position, position, centres, radii)
    probabilities = (stationary[:, None] == classes).astype(float)
    outside = np.flatnonzero(stationary == len(OUTCOMES) - 1)
    offsets = scale * noise
    for start in range(0, len(outside), BLOCK_SIZE):
        indexes = outside[start:start + BLOCK_SIZE]
        origins = np.repeat(position[indexes], len(noise), axis=0)
        motion = velocity[indexes, None, :] + offsets
        endpoints = origins + HORIZON * motion.reshape(-1, 2)
        contacts = first_entry(origins, endpoints, centres, radii).reshape(-1, len(noise))
        probabilities[indexes] = np.column_stack([
            (contacts == outcome).mean(axis=1) for outcome in classes
        ])
    return probabilities


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("predictions.csv"))
    parser.add_argument(
        "--model",
        choices=(
            "spatial", "straight", "graph", "boosted", "transport", "track",
            "split-arrival", "echo-ensemble", "spline-competing",
        ),
        default="spatial",
    )
    parser.add_argument(
        "--development-only", action="store_true",
        help="use only the development outcomes to reproduce the frozen holdout evaluation",
    )
    args = parser.parse_args()

    radar, flights, centres, radii = load_inputs(args.data)
    radar_ids = {row["sleigh_id"] for row in radar}
    calibration = read_rows(args.data / "calibration.csv")
    if {row["sleigh_id"] for row in calibration} - radar_ids:
        raise ValueError("Calibration contains sleigh IDs that are missing from the radar.")

    position, velocity, covariance = reconstruct(radar, flights)
    if args.model != "straight":
        training_outcomes = {
            row["sleigh_id"]: OUTCOMES.index(row["destination"])
            for row in calibration
            if not args.development_only or row["sleigh_id"] not in HOLDOUT_IDS
        }
        outcomes = np.array([training_outcomes.get(row["sleigh_id"], -1) for row in radar])
        if args.model == "spatial":
            from src.spatial import spatial_probabilities

            probabilities = spatial_probabilities(position, velocity, centres, radii, outcomes)
        elif args.model in ("track", "split-arrival"):
            from src.refinements import refined_probabilities

            probabilities = refined_probabilities(
                position, velocity, centres, radii, covariance, outcomes, args.model
            )
        elif args.model == "echo-ensemble":
            from src.latent import echo_ensemble_probabilities

            probabilities = echo_ensemble_probabilities(position, velocity, centres, radii, covariance, outcomes)
        elif args.model == "spline-competing":
            from src.competing import spline_competing_probabilities

            probabilities = spline_competing_probabilities(position, velocity, centres, radii, covariance, outcomes)
        else:
            from src.candidates import candidate_probabilities

            probabilities = candidate_probabilities(
                position, velocity, centres, radii, covariance, outcomes, args.model
            )
    else:
        probabilities = straight_probabilities(
            position, velocity, centres, radii, sample_velocities(covariance), NOISE_SCALE
        )
    with args.output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["sleigh_id", *(f"p_{name}" for name in OUTCOMES)])
        for row, values in zip(radar, probabilities):
            writer.writerow([row["sleigh_id"], *(format(value, ".11f") for value in values)])


if __name__ == "__main__":
    main()
