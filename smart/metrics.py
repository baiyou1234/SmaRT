"""Per-volume region metrics on the three-dimensional inference grid."""

import csv

import numpy as np
from scipy.ndimage import binary_erosion, distance_transform_edt

from .data import mask

REGIONS = ("ET", "TC", "WT")
FIELDS = ("dice", "iou", "sensitivity", "hd95")


def surface_hd95(a, b):
    """Pooled 95th percentile of both directed six-neighbor surface distances."""
    if a.ndim != 3 or a.shape != b.shape:
        raise ValueError("HD95 expects aligned 3D masks")
    if not a.any() or not b.any():
        return None
    xyz = np.nonzero(a | b)
    cut = tuple(slice(t.min(), t.max() + 1) for t in xyz)
    s, t = (m ^ binary_erosion(m) for m in (a[cut], b[cut]))
    distances = np.concatenate((distance_transform_edt(~s)[t], distance_transform_edt(~t)[s]))
    return float(np.percentile(distances, 95))


def regions(y):
    return (y == 3, (y == 1) | (y == 3), y > 0)


def metrics(pred, gt):
    if pred.shape != gt.shape or pred.ndim != 3:
        raise ValueError("Expected aligned [D,H,W] masks")
    for region, a, b in zip(REGIONS, regions(pred), regions(gt)):
        n = int(a.sum())
        g = int(b.sum())
        t = int((a & b).sum())
        yield {
            "region": region,
            "tp": t,
            "fp": n - t,
            "fn": g - t,
            "dice": 2 * t / (n + g) if n + g else 1.0,
            "iou": t / (n + g - t) if n + g else 1.0,
            "sensitivity": t / g if g else None,
            "hd95": surface_hd95(a, b),
        }


def summarize(rows):
    for region in REGIONS:
        part = [r for r in rows if r["region"] == region]
        result = {"region": region, "cases": len(part)}
        for metric in FIELDS:
            valid = [r[metric] for r in part if r[metric] is not None]
            result[metric] = float(np.mean(valid)) if valid else None
            result[metric + "_n"] = len(valid)
        result["misses"] = sum(r["fn"] > 0 and r["tp"] + r["fp"] == 0 for r in part)
        result["empty_reference_with_prediction"] = sum(
            r["tp"] + r["fn"] == 0 and r["fp"] > 0 for r in part
        )
        result["both_empty"] = sum(r["tp"] + r["fn"] + r["fp"] == 0 for r in part)
        yield result


def write_csv(path, rows):
    with path.open("x", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def evaluate(predictions, labels, ids, out):
    rows = []
    for key in ids:
        for r in metrics(mask(predictions, key), mask(labels, key)):
            rows.append(dict(case=key, **r))
    summary = list(summarize(rows))
    write_csv(out / "cases.csv", rows)
    write_csv(out / "summary.csv", summary)
    for row in summary:
        print(row)
