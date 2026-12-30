"""Fixed pseudo-label generator used to fit the integrity calibrator."""

from itertools import product

import numpy as np
import torch
from scipy.ndimage import (
    binary_dilation,
    distance_transform_edt,
    find_objects,
    generate_binary_structure,
    label,
    uniform_filter,
)
from torch.nn import functional as F


def edge(base, alternative):
    # Change only whole-lesion membership where edema already dominates.
    b, c, e, t = base.unbind(1)
    margin = alternative[:, 1:].amax(1) - alternative[:, 0]
    # Interpolate toward volume-normalized ensemble when edema wins.
    alpha = ((e - torch.maximum(c, t)) / 1.5).clamp(0, 1)
    return torch.stack((b + alpha * ((e - b) - margin), c, e, t), 1)


def completion(base, ih):
    # Adaptive score from the integrity head, without ground-truth anchors.
    b, c, e, t = base.unbind(1)
    pred = base.argmax(1)
    core = (pred == 1) | (pred == 3)
    edema = pred == 2
    if core.sum() < 8 or edema.sum() < 8:
        return base
    # Local proportion within the predicted lesion (two spatial scales).
    masks = torch.stack((core, pred != 0), 1).float()
    near = F.avg_pool3d(masks, 3, 1, 1)
    far = F.avg_pool3d(masks, 5, 1, 2)
    support = 0.5 * (
        near[:, 0] / near[:, 1].clamp_min(0.4) + far[:, 0] / far[:, 1].clamp_min(0.4)
    )
    # TC-vs-edema score relative to this volume's edema distribution.
    score = torch.logsumexp(ih[:, (1, 3)], 1) - ih[:, 2]
    bulk = score[edema]
    evidence = torch.sigmoid((score - bulk.mean()) / (bulk.std(unbiased=False).clamp_min(0.5)))
    # Require both local support and integrity evidence for outward movement.
    fill = edema & (support * evidence > 0.115) & (evidence > 0.38)
    return torch.stack((b, torch.where(fill, e + 0.01, c), e, t), 1)


@torch.inference_mode()
def constrain(x, y0, y1):
    assert x.ndim == 4 and x.shape[0] == 4 and y0.shape == y1.shape == x.shape[1:]
    assert y0.dtype == y1.dtype == np.uint8
    mask = y1 != y0
    assert ((y0[mask] == 2) & (y1[mask] == 1)).all()
    if not mask.any():
        return y0.copy()
    # 13 opposing ray pairs. An interior gap has support on both sides.
    points = np.array(np.nonzero(mask))
    core = (y0 == 1) | (y0 == 3)
    pad = np.pad(core, 6)
    spans = np.zeros(points.shape[1], np.int16)
    for delta in product([-1, 0, 1], repeat=3):
        if delta <= (0, 0, 0):
            continue
        v = np.array(delta)[:, None]

        def hits(s, v=v):
            return np.logical_or.reduce(
                [pad[tuple(points + 6 + i * s * v)] for i in range(1, 7)]
            )

        spans += hits(1) & hits(-1)
    # Standardize estimated MRI contrasts within the predicted lesion.
    sl = tuple(
        slice(max(0, v.min() - 5), min(n, v.max() + 6))
        for v, n in zip(np.nonzero(y0), y0.shape)
    )
    labels = y0[sl]
    ed = labels == 2
    core1 = labels == 1
    cs = mask[sl]

    def local(t):
        return uniform_filter(t.astype(np.float32), size=5, mode="constant")

    inside = local(labels > 0)[cs]
    accept = (spans >= 4) & (inside >= 0.70)
    if core1.sum() >= 12 and ed.sum() >= 20:
        # Candidate similarity to local core-only versus local stable edema.
        known = ed & ~cs
        wc, ww = local(core1), local(known)
        dcore = 0.0
        dother = 0.0
        for img in x:
            t = img[sl]
            fv = t[labels > 0]
            z = (t - fv.mean()) / max(fv.std(), 1e-3)
            dcore += ((z - local(z * core1) / wc.clip(0.001)) ** 2)[cs]
            dother += ((z - local(z * known) / ww.clip(0.001)) ** 2)[cs]
        accept |= (wc[cs] > 0.12) & (ww[cs] > 0.04) & (inside >= 0.8) & (dcore < 0.65 * dother)
    y = y0.copy()
    y[tuple(points[:, accept])] = 1
    return y


def _relative(v, rim, minimum):
    # Robust standardisation in the predicted peripheral edema, per lesion.
    samples = v[rim]
    mid = np.median(samples)
    scale = max(float(1.4826 * np.median(np.abs(samples - mid))), minimum)
    return (v - mid) / scale


def core(x, y, h):
    """Return a fresh uint8 mask. Label 2 can become 1, never the reverse.

    x: [4,D,H,W] MRI, h: [4,D,H,W] mean aligned IH logits before softmax.
    y: [D,H,W] preliminary segmentation.
    """
    if y.ndim != 3 or y.dtype != np.uint8 or x.shape != (4,) + y.shape or h.shape != x.shape:
        raise ValueError(
            "Expected aligned 4-channel MRI/IH and three-dimensional uint8 prediction"
        )
    out = y.copy()
    if not (y == 2).any():
        return out
    neighbourhood = np.ones((3, 3, 3), dtype=bool)
    cc, count = label(y != 0, neighbourhood)
    sizes = np.bincount(cc.ravel(), minlength=count + 1)
    for k, box in enumerate(find_objects(cc), start=1):
        if sizes[k] < 27:
            continue
        wt = cc[box] == k
        edema = wt & (y[box] == 2)
        if np.count_nonzero(edema) < 16:
            continue
        # Explicit background padding also handles a lesion touching the grid boundary.
        depth = distance_transform_edt(np.pad(wt, 1))[1:-1, 1:-1, 1:-1]
        rim = depth[edema] <= 1
        if np.count_nonzero(rim) < 8 or rim.all():
            continue

        # Average only within the class under review. Do not leak high IH
        # scores from already classified ET, TC or an adjacent component.
        mass = uniform_filter(edema.astype(np.float32), 3, mode="constant")[edema]

        def local(a, edema=edema, mass=mass):
            q = np.where(edema, a, np.float32(0)).astype(np.float32, copy=False)
            return uniform_filter(q, 3, mode="constant")[edema] / mass

        ih = np.logaddexp(h[1][box], h[3][box]) - h[2][box]
        evidence = _relative(local(ih), rim, 0.5)
        if not (evidence > 0.5).any():
            continue
        # Departure from the lesion's own rim in the four MRI sequences.
        # This is corroboration only; MRI alone cannot create any core.
        contrast2 = np.zeros_like(evidence)
        for image in x:
            z = _relative(local(image[box]), rim, 0.1)
            contrast2 += z * z
        contrast = _relative(np.sqrt(contrast2 / 4), rim, 0.5).clip(0, 1)
        interior = (depth[edema] - 1) / max(float(depth.max()) - 1, 1.0)
        # A two-standard-deviation margin for a seedless lesion, with up to
        # one unit of support each from depth and local MRI. Demand stronger
        # evidence as the pre-existing core occupies more of this lesion.
        occupied = 1.0 - evidence.size / float(sizes[k])
        keep = (
            (~rim)
            & (evidence > 0.5)
            & (evidence + contrast + interior > 2 * (1 + np.sqrt(occupied)))
        )
        if not keep.any():
            continue
        proposal = np.zeros_like(wt)
        proposal[edema] = keep
        islands, _ = label(proposal, neighbourhood)
        # Suppress isolated proposals smaller than the volume of a 2x2x2 block.
        supported = np.bincount(islands.ravel()) >= 8
        supported[0] = False
        out[box][supported[islands]] = 1
    return out


def grow(x, y, c, n):
    out = y.copy()
    core = (y == 1) | (y == 3)
    if not core.any() or not (y == 2).any():
        return out
    box = tuple(
        slice(max(0, t.min() - 2), min(t.max() + 3, d)) for t, d in zip(np.nonzero(y), y.shape)
    )
    labels = y[box]
    wt = labels > 0
    tc = core[box]
    ed = labels == 2
    sl = (slice(None),) + box

    def smooth(t, k=3):
        return uniform_filter(t.astype(np.float32), k, mode="constant")

    inside = smooth(wt)
    # Preserve outer margins and let high background predictions veto growth.
    z = n[sl]
    fg = z[1:].max(axis=0) - z[0]
    delta = np.logaddexp(z[1], z[3]) - z[2]
    ref = delta[ed]
    mid = np.median(ref)
    scale = max(0.5, 1.4826 * np.median(abs(ref - mid)))
    support = (delta - mid) / scale
    # Compare local multisequence intensities to known TC versus peripheral edema.
    border = ed & (inside < 0.99)
    if border.sum() < 8:
        border = ed
    key = (labels == 1) if (labels == 1).sum() >= 8 else tc
    dc = 0.0
    de = 0.0
    for im in x[sl]:
        unit = max(0.1, im[wt].std())
        dc = dc + ((im - np.median(im[key])) / unit) ** 2
        de = de + ((im - np.median(im[border])) / unit) ** 2
    contrast = (de - dc) / (de + dc + 1.0)
    # Larger initial cores require stronger evidence.
    occupancy = float(tc.sum()) / float(wt.sum())
    cutoff = 0.5 + np.sqrt(occupancy)
    eligible = ed & (inside > 0.65) & (fg > 0.0) & (support > 0.0)
    graph = generate_binary_structure(3, 2)
    state = tc
    # Three radius-one expansions. Never traverse an unsupported voxel.
    for j in range(3):
        frontier = binary_dilation(state, structure=graph) & ~state & eligible
        if not frontier.any():
            break
        near = smooth(state) / np.maximum(inside, 0.5)
        merit = 0.5 * support + contrast + 2 * near
        add = frontier & (near >= 2 / 27) & (merit > cutoff + 0.25 * j)
        if not add.any():
            break
        state = state | add
    v = out[box]
    v[state & ed] = 1
    return out


def pseudo_mask(x, views):
    """Generate a fixed core/edema target from the full adapted student."""
    z = edge(views.base, views.alt)
    c, h, n = views.c, views.h, views.n

    def mask(t):
        return t.argmax(1)[0].byte().cpu().numpy()

    image = x[0].cpu().numpy()
    y = constrain(image, mask(z), mask(completion(z, h)))
    if 8 * int(np.count_nonzero(y & 1)) < np.count_nonzero(y):
        integrity, main, connectivity = [v[0].cpu().numpy() for v in (h, c, n)]
        first = core(image, y, integrity)
        y = grow(image, first, main, connectivity)
    return torch.as_tensor(y, device=x.device)[None]
