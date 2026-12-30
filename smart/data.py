"""BraTS volumes and ordered manifests for the 128-cubed model grid."""

import hashlib
from pathlib import Path

import numpy as np
import torch

CHANNELS = ("t1c", "t1n", "t2w", "t2f")
GRID = (128,) * 3


def case_ids(directory, manifest=None, suffix=".npy"):
    if manifest:
        ids = [
            s.strip()
            for s in Path(manifest).read_text(encoding="utf-8-sig").splitlines()
            if s.strip()
        ]
    elif suffix:
        ids = sorted(p.stem for p in directory.glob("*" + suffix))
    else:
        ids = sorted(p.name for p in directory.iterdir() if p.is_dir())
    if not ids or len(ids) != len(set(ids)):
        raise ValueError("Expected a nonempty list of distinct case IDs")
    if any(k in (".", "..") or "/" in k or "\\" in k or ":" in k for k in ids):
        raise ValueError("A case ID must be a filename stem")
    return ids


def label_map(y, mapping):
    if len(mapping) < 1 or mapping[0] != 0 or any(v not in range(4) for v in mapping):
        raise ValueError(
            "Provide a mapping from raw indices to 0, 1, 2 or 3, preserving background"
        )
    if not np.isin(y, np.arange(len(mapping))).all():
        raise ValueError("Found a label outside --label-map")
    return np.asarray(mapping, dtype=np.uint8)[y.astype(np.int64)]


def prepare_case(folder, labels=False, mapping=(0, 1, 2, 3)):
    """Read either the image channels or the annotation, with matched geometry."""
    import nibabel as nib
    from monai import transforms as T

    def open_nii(tag):
        return nib.load(str(folder / f"{folder.name}-{tag}.nii.gz"))

    ref = open_nii(CHANNELS[0])
    arrays = []
    for tag in ("seg",) if labels else CHANNELS:
        vol = open_nii(tag)
        if (
            len(vol.shape) != 3
            or ref.shape != vol.shape
            or not np.allclose(ref.affine, vol.affine, atol=1e-4)
        ):
            raise ValueError(f"{folder.name}: geometry mismatch for {tag}")
        x = vol.get_fdata(dtype=np.float32)
        if not np.isfinite(x).all() or (not labels and not np.any(x)):
            raise ValueError(f"{folder.name}: invalid volume for {tag}")
        arrays.append(label_map(x, mapping).astype(np.float32) if labels else x)
    steps = [
        T.SpatialPad((218,) * 3, method="symmetric", mode="constant"),
        T.Resize(GRID, mode="nearest" if labels else "trilinear"),
    ]
    if not labels:
        steps.append(T.NormalizeIntensity(nonzero=True, dtype=np.float32))
    out = T.Compose(steps)(np.stack(arrays)).as_tensor()
    if not torch.isfinite(out).all():
        raise ValueError("Invalid preprocessed values")
    return out[0].byte().numpy() if labels else out.float().numpy()


def image(directory, key, device):
    x = np.load(directory / (key + ".npy"), allow_pickle=False)
    if x.shape != (4, *GRID) or x.dtype != np.float32 or not np.isfinite(x).all():
        raise ValueError(f"{key}: expected a finite float32 [4,128,128,128] image")
    return torch.from_numpy(np.ascontiguousarray(x))[None].to(device)


def mask(directory, key):
    y = np.load(directory / (key + ".npy"), allow_pickle=False)
    if y.shape != GRID or not np.isin(y, [0, 1, 2, 3]).all():
        raise ValueError(f"{key}: expected a three-dimensional label mask on the model grid")
    return y.astype(np.uint8)


def save_array(directory, key, values):
    with (directory / (key + ".npy")).open("xb") as f:
        np.save(f, values, allow_pickle=False)


def calibration_ids(ids):
    """Use the first third in the cohort's stable calibration order."""
    if not ids:
        raise ValueError("No calibration cases")
    ordered = sorted(ids, key=lambda k: hashlib.sha256(("split31|" + k).encode()).digest())
    return ordered[: max(1, len(ids) // 3)]
