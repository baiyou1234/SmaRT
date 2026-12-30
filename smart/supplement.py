"""Run the four additional inference experiments on saved students from both cohorts."""

import argparse
import csv
import math
from pathlib import Path
from statistics import mean

from . import data, metrics, pipeline
from .__main__ import run as smart


def region_mean(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    if sorted(row["region"] for row in rows) != sorted(metrics.REGIONS):
        raise ValueError(f"Expected one row each for ET, TC and WT in {path}")
    values = [float(row["dice"]) for row in rows]
    if not all(math.isfinite(v) and 0 <= v <= 1 for v in values):
        raise ValueError(f"Invalid Dice in {path}")
    return mean(values)


def combine(ssa, ped):
    a, b = region_mean(ssa), region_mean(ped)
    return {"ssa_dice": a, "ped_dice": b, "mean_dice": (a + b) / 2}


def checkpoint(root, arm):
    folder = root if arm == "full" else root / arm
    return folder / "student.pt", folder / "calibration.json"


def validate(root):
    if not (root / "images").is_dir() or not (root / "labels").is_dir():
        raise ValueError(f"Missing images or labels under {root}")
    if data.case_ids(root / "images") != data.case_ids(root / "labels"):
        raise ValueError(f"Image and label IDs differ under {root}")
    for arm in pipeline.READOUTS.values():
        model, calibration = checkpoint(root, arm)
        pipeline.load_calibration(calibration, model, arm)


def run(args=None):
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("ssa", "ped", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--device", default="cuda")
    a = p.parse_args(args)
    if a.out.exists():
        raise FileExistsError(a.out)
    if a.ssa.resolve() == a.ped.resolve():
        raise ValueError("Provide distinct SSA and PED directories")
    cohorts = {"SSA": a.ssa, "PED": a.ped}
    for root in cohorts.values():
        validate(root)
    a.out.mkdir(parents=True)
    rows = []
    for readout, arm in pipeline.READOUTS.items():
        reports = {}
        for name, root in cohorts.items():
            dest = a.out / readout / name
            model, calibration = checkpoint(root, arm)
            predictions = dest / "predictions"
            scores = dest / "scores"
            smart(
                [
                    "predict",
                    "--arm",
                    arm,
                    "--readout",
                    readout,
                    "--device",
                    a.device,
                    "--student",
                    str(model),
                    "--calibration",
                    str(calibration),
                    "--images",
                    str(root / "images"),
                    "--out",
                    str(predictions),
                ]
            )
            smart(
                [
                    "evaluate",
                    "--predictions",
                    str(predictions),
                    "--labels",
                    str(root / "labels"),
                    "--out",
                    str(scores),
                ]
            )
            reports[name] = scores / "summary.csv"
        summary = combine(reports["SSA"], reports["PED"])
        rows.append({"readout": readout, "arm": arm, **summary})
        print(f"{readout}  mean Dice {summary['mean_dice']:.4f}", flush=True)
    metrics.write_csv(a.out / "supplement.csv", rows)


if __name__ == "__main__":
    run()
