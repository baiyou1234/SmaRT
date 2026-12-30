"""Continuous 26-neighbour core evidence from the connectivity decoder."""

import torch
from torch.nn import functional as F


def _neighbours(x):
    # Exclude the centre. No wrapping between opposite faces of the scan.
    s = F.avg_pool3d(x[:, None], 3, 1, 1, count_include_pad=True)[:, 0]
    return ((27.0 * s - x) / 26.0).clamp_min(0.0)


def connectivity_vote(base, c, n):
    """Additive core-vs-edema margin, shape [B,D,H,W], in [0,8].

    Arguments are [B,4,D,H,W] logits in background, core, edema, ET order.
    Use only to compare non-enhancing core with edema inside the foreground.
    All statistics are independent by volume.
    """
    if base.ndim != 5 or base.shape[1] != 4 or c.shape != base.shape or n.shape != base.shape:
        raise ValueError("Expected three aligned [B,4,D,H,W] tensors")
    axes = (1, 2, 3)
    p = (3.0 * base.float()).softmax(1)
    seed = p[:, 1] + p[:, 3]
    edema = p[:, 2]
    whole = seed + edema
    occupancy = seed.sum(axes, True) / whole.sum(axes, True).clamp_min(1.0)
    # Smoothly reduce expansion where a prominent core is already visible.
    reserve = (1.0 + (8.0 * occupancy).pow(3)).reciprocal()

    # Normalize the connectivity decoder's log-odds against the volume's
    # own edema distribution. A constant prediction carries no local evidence.
    n = n.float()
    odds = torch.logaddexp(n[:, 1], n[:, 3]) - n[:, 2]
    mass = edema.sum(axes, True).clamp_min(1.0)
    centre = (odds * edema).sum(axes, True) / mass
    residual = odds - centre
    scale = ((edema * residual.square()).sum(axes, True) / mass + 0.25).sqrt()
    support = torch.sigmoid(3.0 * residual / scale - 0.50)
    nf = n[:, 1:].amax(1) - n[:, 0]
    cf = c[:, 1:].amax(1).float() - c[:, 0].float()
    inside = _neighbours(whole)
    trust = torch.sigmoid(nf + 0.5 * cf) * torch.sigmoid(10.0 * (inside - 0.6))
    affinity = support * trust

    # Two differentiable message-passing steps. The receiving voxel must
    # itself have decoder support, including on the second hop.
    reached = seed
    for _ in range(2):
        incoming = _neighbours(reached) / inside.clamp_min(0.5)
        link = affinity * (-torch.expm1(-7.0 * incoming))
        reached = seed + edema * link

    gap = (base[:, 2].float() - base[:, 1].float()).clamp(0.0, 6.0)
    return (reserve * link * whole * (gap + 2.0)).to(base.dtype)
