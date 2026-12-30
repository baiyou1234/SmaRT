"""Reproduce the WT reliability statistics and optional Figures 5 and 6."""

import argparse
import json
from pathlib import Path

import numpy as np

from . import data, metrics

MODELS = {"NoTTA": "notta_wt", "SmaRT": "wt"}
PANELS = {
    "noCsH": "w/o CsH loss",
    "noIH": "w/o IH",
    "noCnH": "w/o CnH",
    "noAug": "w/o aug.",
    "noStyle": "w/o style + fusion",
    "full": "SmaRT",
}
COLORS = {"TP": "#2CC85F", "FP": "#3183FF", "FN": "#FF3636", "uncertain": "#FFDE32"}


def check_probability(prob):
    if not np.isfinite(prob).all() or np.any((prob < 0) | (prob > 1)):
        raise ValueError("WT probabilities must be finite and in [0, 1]")


class Reliability:
    """Pool voxels across cases. A probability of exactly one belongs to bin 9."""

    def __init__(self):
        self.count = np.zeros(10, dtype=np.int64)
        self.sum_p = np.zeros(10)
        self.sum_y = np.zeros(10)
        self.squared_error = 0.0

    def update(self, prob, labels, roi):
        if prob.shape != labels.shape or prob.shape != roi.shape or roi.dtype != bool:
            raise ValueError("Expected aligned probabilities, labels and a boolean ROI")
        check_probability(prob)
        p = prob[roi].astype(np.float64)
        y = (labels[roi] > 0).astype(np.float64)
        index = np.minimum(9, (10 * p).astype(int))
        self.count += np.bincount(index, minlength=10)
        self.sum_p += np.bincount(index, p, minlength=10)
        self.sum_y += np.bincount(index, y, minlength=10)
        self.squared_error += ((p - y) ** 2).sum()

    def summary(self):
        total = int(self.count.sum())
        if not total:
            raise ValueError("No nonzero input voxels to score")

        def means(values):
            return [float(v / n) if n else None for v, n in zip(values, self.count)]

        return {
            "n": self.count.tolist(),
            "x": means(self.sum_p),
            "y": means(self.sum_y),
            "ece": float(np.abs(self.sum_p - self.sum_y).sum() / total),
            "brier": float(self.squared_error / total),
        }


def slice_errors(pred, labels, prob, threshold):
    """Apply the uncertainty overlay after converting class masks to WT."""
    if pred.shape != labels.shape or prob.shape != labels.shape:
        raise ValueError("Prediction, reference and probability slices must align")
    check_probability(prob)
    yellow = 100 * (1 - np.abs(2 * prob.astype(np.float64) - 1)) > threshold
    y, g = pred > 0, labels > 0
    regions = {
        "TP": y & g & ~yellow,
        "FP": y & ~g & ~yellow,
        "FN": ~y & g & ~yellow,
        "uncertain": yellow,
    }
    return regions, {key: int(mask.sum()) for key, mask in regions.items()}


def volume(directory, case):
    prob = np.load(directory / (case + ".npy"), allow_pickle=False)
    if prob.shape != data.GRID or not np.issubdtype(prob.dtype, np.floating):
        raise ValueError(f"Expected a floating-point WT volume for {case} in {directory}")
    check_probability(prob)
    return prob


def calibration(root, cases):
    stats = {method: Reliability() for method in MODELS}
    for case in cases:
        image = data.image(root / "images", case, "cpu")[0].numpy()
        roi = (image != 0).any(axis=0)
        gt = data.mask(root / "labels", case)
        for method, folder in MODELS.items():
            stats[method].update(volume(root / folder, case), gt, roi)
    return {method: r.summary() for method, r in stats.items()}


def axial(a, z):
    return np.rot90(a[:, :, z], -1)


def figure5(root, case, z, out):
    from .plotting import plot_errors

    flair = axial(data.image(root / "images", case, "cpu")[0, 3].numpy(), z)
    gt = axial(data.mask(root / "labels", case), z)
    rows = []
    panels = {}
    for method, folder in MODELS.items():
        masks = "notta" if method == "NoTTA" else "predictions"
        pred = axial(data.mask(root / masks, case), z)
        prob = axial(volume(root / folder, case), z)
        overlays = []
        for threshold in (25, 50, 75, 100):
            regions, counts = slice_errors(pred, gt, prob, threshold)
            rows.append(dict(case=case, slice=z, method=method, threshold=threshold, **counts))
            overlays.append((threshold, regions, counts))
        panels[method] = (pred > 0, overlays)
    metrics.write_csv(out / "fig5.csv", rows)
    plot_errors(out / "fig5.pdf", flair, gt > 0, panels, COLORS)


def figure6(root, case, z, out, report, count):
    from .plotting import plot_calibration

    gt = axial(data.mask(root / "labels", case), z) > 0
    if not gt.any():
        raise ValueError("Figure 6 requires a slice with a nonempty WT reference")
    starts = [min(64, max(0, int((t.min() + t.max()) / 2) - 32)) for t in np.where(gt)]
    crop = tuple(slice(start, start + 64) for start in starts)
    if gt[crop].sum() != gt.sum():
        raise ValueError("Reference extends outside the 64 x 64 Figure 6 crop")
    panels = {}
    for arm, name in PANELS.items():
        directory = root if arm == "full" else root / arm
        panels[name] = axial(volume(directory / "wt", case), z)[crop]
    plot_calibration(out / "fig6.pdf", gt[crop], panels, report, count)


def run(args=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", required=True, type=Path, help="One cohort's run directory")
    p.add_argument("--out", required=True, type=Path, help="New output directory")
    p.add_argument("--cases", type=Path, help="Optional explicit cohort manifest")
    for n, default in [(5, 71), (6, 62)]:
        p.add_argument(f"--fig{n}-case", help=f"Render Figure {n} for this case ID")
        p.add_argument(f"--fig{n}-slice", type=int, default=default, help="Zero-based axial index")
    a = p.parse_args(args)
    if a.out.exists():
        raise FileExistsError(a.out)
    cases = data.case_ids(a.root / "images", a.cases)
    for key, z in [(a.fig5_case, a.fig5_slice), (a.fig6_case, a.fig6_slice)]:
        if key is not None and (key not in cases or not 0 <= z < data.GRID[2]):
            p.error("Select a case in the cohort and a slice in [0, 127]")
    report = calibration(a.root, cases)
    a.out.mkdir(parents=True)
    (a.out / "calibration.json").write_text(
        json.dumps(report, indent=2, allow_nan=False), encoding="utf8"
    )
    for name, row in report.items():
        print(f"{name} ({len(cases)} volumes) ECE {row['ece']:.4f}  Brier {row['brier']:.4f}")
    if a.fig5_case:
        figure5(a.root, a.fig5_case, a.fig5_slice, a.out)
    if a.fig6_case:
        figure6(a.root, a.fig6_case, a.fig6_slice, a.out, report, len(cases))


if __name__ == "__main__":
    run()
