"""Use the official scorer on both frozen forecasts and report paired errors."""

import argparse
import csv
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np

from predict import OUTCOMES, read_rows
from src.holdout import HOLDOUT_IDS
from validation.straight import DATA, SPLIT, brier, paired_difference


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--straight", type=Path, required=True)
    parser.add_argument("--spatial", type=Path, required=True)
    args = parser.parse_args()

    reserved = {row["sleigh_id"] for row in read_rows(SPLIT) if row["split"] == "holdout"}
    if reserved != HOLDOUT_IDS:
        raise ValueError("The fixed split and the offline runner's reserved IDs differ.")
    truth = {
        row["sleigh_id"]: row["destination"]
        for row in read_rows(DATA / "calibration.csv") if row["sleigh_id"] in reserved
    }
    if truth.keys() != reserved:
        raise ValueError("Holdout outcomes are missing from the calibration data.")

    forecasts = []
    with TemporaryDirectory() as directory:
        truth_path = Path(directory) / "holdout.csv"
        with truth_path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(("sleigh_id", "destination"))
            writer.writerows(sorted(truth.items()))

        for name, path in (("Straight-line", args.straight), ("Spatial", args.spatial)):
            print(name, flush=True)
            subprocess.run([
                sys.executable, "-B", str(DATA.parent / "score.py"), "--radar",
                str(DATA / "radar.csv"), "--truth", str(truth_path), "--predictions", str(path),
            ], check=True)
            by_id = {row["sleigh_id"]: row for row in read_rows(path)}
            forecasts.append(np.array([
                [float(by_id[key][f"p_{outcome}"]) for outcome in OUTCOMES] for key in sorted(truth)
            ]))

    destination = np.array([OUTCOMES.index(truth[key]) for key in sorted(truth)])
    target = np.eye(len(OUTCOMES))[destination]
    straight, spatial = [brier(probabilities, target) for probabilities in forecasts]
    paired_difference("Spatial minus straight-line", spatial - straight)
    print("Outcome          Count    Straight-line      Spatial")
    for index, name in enumerate(OUTCOMES):
        group = destination == index
        if np.any(group):
            print(f"{name:16} {group.sum():5d}       {straight[group].mean():.5f}      {spatial[group].mean():.5f}")
    print(f"Mean no-contact probability: straight {forecasts[0][:, -1].mean():.4f}, "
          f"spatial {forecasts[1][:, -1].mean():.4f}, observed {target[:, -1].mean():.4f}")


if __name__ == "__main__":
    main()
