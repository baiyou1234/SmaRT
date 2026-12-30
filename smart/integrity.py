"""Soft integrity vote from aligned student network logits only."""

import torch
import torch.nn.functional as F


def integrity_vote(base, c, h):
    """Return an additive [1,D,H,W] adjustment to logit 1 minus logit 2.

    base: fused logits, c/h: aligned mean main and integrity logits.
    All three are [1,4,D,H,W]. Apply to the conditional pair, preserving
    max(base[:,1],base[:,2]) to leave WT and ET decisions unchanged.
    """
    if (
        base.ndim != 5
        or base.shape[:2] != (1, 4)
        or c.shape != base.shape
        or h.shape != base.shape
    ):
        raise ValueError("Expected three aligned [1,4,D,H,W] logits")
    base, c, h = base.float(), c.float(), h.float()
    _bg, core, edema, _et = base.unbind(1)
    # Smooth class evidence. The same expression applies with or without
    # auxiliary logits.
    p = (1.5 * base).softmax(1)
    wt = p[:, 1:].sum(1)
    tc = p[:, 1] + p[:, 3]

    def local(x):
        return F.avg_pool3d(x[:, None], 3, stride=1, padding=1)[:, 0]

    interior = local(wt)
    # Use a soft edema reference, favoring peripheral rather than uncertain
    # central voxels. The variance floor limits noisy votes in tiny tumors.
    ed = p[:, 2]
    ref = ed * (1.25 - interior)
    mass = ref.sum()
    w = ref / mass.clamp_min(1e-6)

    def standardized(x, floor):
        centered = x - (w * x).sum()
        return centered * torch.rsqrt((w * centered.square()).sum() + floor**2)

    # TC-vs-edema evidence, averaged only over soft edema support to avoid
    # leakage of strong ET logits into the peripheral reference.
    odds = torch.logaddexp(h[:, 1], h[:, 3]) - h[:, 2]
    near = local(ed * odds) / local(ed).clamp_min(1e-5)
    evidence = standardized(0.5 * (odds + near), 0.5)

    # The original integrity loss directly supervises foreground vs background.
    # Treat the extra foreground evidence as a bounded secondary vote only.
    def fg(x):
        return torch.logsumexp(x[:, 1:], 1) - x[:, 0]

    surplus = standardized(fg(h), 0.5).tanh()
    occupied = tc.sum() / wt.sum().clamp_min(1.0)
    # A high core fraction raises the bar for additional completion.
    score = evidence + 0.20 * surplus + 1.8 * (interior - 0.8)
    score = score - (1.15 + 1.75 * torch.sqrt(occupied + 1e-6))
    # A bounded additive logit vote scales with the current deficit. Suppress
    # votes outside a well-supported lesion or without a reliable reference.
    trust = (mass / (mass + 8.0)) * interior.square()
    deficit = (edema - core).clamp(0.0, 56.0)
    # Continuous shrinkage when a comparatively large core already exists.
    ratio = (3.0 * base).softmax(1)
    load = (ratio[:, 1] + ratio[:, 3]).sum() / ratio[:, 1:].sum().clamp_min(1.0)
    reserve = 1.0 / (1.0 + (load * 8.0).pow(3))
    return (deficit + 4.0) * trust * torch.sigmoid(2.5 * score) * (0.35 + 0.95 * reserve)


def core_log_odds(x):
    return torch.logaddexp(x[:, 1].float(), x[:, 3].float()) - x[:, 2].float()


def _near(x):
    return F.avg_pool3d(x[:, None], 3, 1, 1)[:, 0]


def _relative(x, ref, floor):
    w = ref / ref.sum().clamp_min(1e-6)
    offset = x - (x * w).sum()
    return offset * torch.rsqrt((w * offset.square()).sum() + floor**2)


@torch.no_grad()
def training_targets(base, c, h, n, teacher):
    """One volume. Return soft targets and weights for unreduced binary CE.

    Sum (weight * loss) over voxels, and average those sums over cases.
    Small support is downweighted. An empty prediction gives zero weights.
    """
    if (
        base.ndim != 5
        or tuple(base.shape[:2]) != (1, 4)
        or any(t.shape != base.shape for t in (c, h, n))
        or teacher.shape != base[:, 0].shape
    ):
        raise ValueError(
            "Expected aligned [1,4,D,H,W] logits and [1,D,H,W] teacher predictions"
        )
    q = teacher.to(device=base.device)
    y = base.argmax(1)
    tumor = (q > 0).float()
    core = ((q == 1) | (q == 3)).float()
    interior = _near(tumor)
    support = _near(core)
    edema = (y == 2).float()
    # Compare to nearby edema, avoiding contamination by established core.
    odds = 0.5 * core_log_odds(h) + 0.25 * (core_log_odds(c) + core_log_odds(n))
    local = _near(edema * odds) / _near(edema).clamp_min(1e-6)
    evidence = _relative(0.5 * (local + odds), edema * (1.25 - interior), 0.5)
    confidence = torch.sigmoid(2.0 * (evidence - 0.5))
    # Clear expansions from the teacher receive the largest share of positive mass.
    added = ((q == 1) & (y == 2)).float()
    fill = added * (0.15 + 0.85 * interior * (0.5 * confidence + 0.5 * support))
    anchor = core * ((y == 1) | (y == 3)).float()
    anchor *= 0.25 + 0.75 * support
    # Limit teacher overrides to enclosed, strongly supported holes.
    # Explicit zero padding prevents opposite image edges from touching.
    pad = F.pad(core, (1, 1, 1, 1, 1, 1))
    enclosed = (
        pad[:, :-2, 1:-1, 1:-1] * pad[:, 2:, 1:-1, 1:-1]
        + pad[:, 1:-1, :-2, 1:-1] * pad[:, 1:-1, 2:, 1:-1]
        + pad[:, 1:-1, 1:-1, :-2] * pad[:, 1:-1, 1:-1, 2:]
    )
    stable = (q == 2) & (y == 2)
    hole = stable & (enclosed >= 2) & (support > 0.5) & (evidence > 0.8)
    # Include easy as well as hard negatives, never the background.
    negative = (stable & ~hole).float() * (0.5 + confidence + support)

    def group(a, minimum):
        return a / a.sum().clamp_min(minimum)

    # Fallback to existing TC examples when a case has no new voxels.
    trust = (fill.sum() / 8.0).clamp_max(1.0)
    weak = hole.float() * confidence
    weight = (
        0.37 * group(fill, 8.0)
        + (0.45 - 0.35 * trust) * group(anchor, 24.0)
        + 0.03 * group(weak, 8.0)
        + 0.50 * group(negative, 32.0)
    )
    # Suppress one-class volumes instead of biasing the classifier intercept.
    paired = ((core.sum() + weak.sum()) / 8.0).clamp_max(1.0)
    paired *= (negative.sum() / 16.0).clamp_max(1.0)
    weight *= 0.10 + 0.90 * paired
    target = 0.98 * anchor.gt(0).float() + (0.65 + 0.33 * confidence) * added
    target += 0.70 * hole.float() + 0.02 * (stable & ~hole).float()
    return target, weight


def modulate(base, vote, score, strength=0.45):
    """Modulate the integrity vote using a calibrated local score.

    Pass score as the raw learned binary logit. A constant
    logit contributes no gain. Preserve the peak of classes 1 and 2 after
    applying the vote to their margin as in fusion.logits.
    """
    if vote.shape != base[:, 0].shape or score.shape != vote.shape:
        raise ValueError("Expected [1,D,H,W] score and integrity vote")
    if not 0 <= strength <= 1:
        raise ValueError("strength must be in [0,1]")
    p = (1.5 * base.float()).softmax(1)
    ref = p[:, 2] * (1.25 - _near(p[:, 1:].sum(1)))
    mass = ref.sum()
    z = _relative(score.float(), ref, 0.35)
    return vote * (1.0 + strength * (mass / (mass + 8.0)) * torch.tanh(z - _near(z) * 0.5))
