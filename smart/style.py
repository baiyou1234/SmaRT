"""Style projections, reference statistics and spatial logit fusion."""

import torch
from torch.nn import functional as F


def style_signal(net, x):
    """Estimate signed style preference for edema over background, in [-1,1].

    Uses the case's style token and last 1x1 classifier. Concatenating both
    projections treats gamma and beta symmetrically, corresponding to a unit
    positive decoder activation. This projection estimates the relative class preference.
    """
    layer = net.aux_dec1.up_path[-1]
    token = net.enc.style(x)
    shift = torch.cat((layer.fc_gamma(token), layer.fc_beta(token)), 1)
    w = net.aux_dec1.last.weight
    direction = (w[2] - w[0]).flatten().repeat(2)[None]
    return (
        F.cosine_similarity(shift.float(), direction.float(), dim=1, eps=1e-6)
        .clamp(-1.0, 1.0)
        .reshape(())
    )


def _margin(z):
    return z[:, 1:].amax(1) - z[:, 0]


def preliminary(base, alt, a, b, style_signal=None):
    """Fuse the two preliminary logit estimates.

    base and alt differ in the normalized single view versus aligned mean.
    a and b are source/volume aligned means. An absent or zero style signal
    retains the same statistical agreement branch.
    """
    if base.ndim != 5 or tuple(base.shape[:2]) != (1, 4):
        raise ValueError("Expected a single [1, 4, D, H, W] case")
    for v in (alt, a, b):
        if v.shape != base.shape or v.device != base.device or v.dtype != base.dtype:
            raise ValueError("All four views must be aligned")
    s = (
        torch.as_tensor(
            0.0 if style_signal is None else style_signal, device=base.device, dtype=base.dtype
        )
        .reshape(())
        .clamp(-1.0, 1.0)
    )
    bg, core, edema, et = base.unbind(1)
    # Only an edema-leading foreground may alter whole-tumor membership.
    # No core/ET class competition or completed binary masks enter the gate.
    lead = (edema - torch.maximum(core, et)).relu()
    delta = _margin(alt) - _margin(base)
    response = (_margin(b) - _margin(a)).tanh()
    # Raise weight when the margin shift agrees with the style direction
    # or the observed change in normalization. Bounded gain stays positive.
    gain = 1.0 + delta.tanh() * (0.6 * s + 0.2 * response)
    weight = (lead * gain / 1.2).tanh()
    return torch.stack((bg - weight * delta, core, edema, et), 1)


def style_vector(net, x):
    """Single unflipped scan. Cache all four decoder scales as one vector."""
    token = net.enc.style(x)
    return torch.cat(
        [
            f(token).reshape(-1)
            for layer in net.aux_dec1.up_path
            for f in (layer.fc_gamma, layer.fc_beta)
        ]
    ).float()


def style_score(v, ref):
    """Return a bounded strength from the 4 scales of gamma/beta projections.

    The reference is a fixed adaptation bank for this checkpoint. Each scale
    gets one vote, independent of its width. The signed projection measures
    whether the scan strengthens or weakens the common modulation direction.
    """
    device = v.device if isinstance(v, torch.Tensor) else None
    ref = torch.as_tensor(ref, dtype=torch.float32, device=device)
    if ref.ndim != 2 or ref.shape[0] < 1 or ref.shape[1] != 480:
        raise ValueError("Expected an N x 480 style reference bank")
    if v is None:
        return ref.new_zeros(())
    v = torch.as_tensor(v, dtype=ref.dtype, device=ref.device)
    if v.shape != ref.shape[1:]:
        raise ValueError("Expected a 480-element style vector")
    votes = []
    for block, value in zip(ref.split((256, 128, 64, 32), 1), v.split((256, 128, 64, 32))):
        mu = block.mean(0)
        d = block - mu
        var = d.square().mean(0)
        delta = value - mu
        power = delta.square()
        magnitude = (power / (power + var + 0.02 * var.mean() + 1.0e-16)).mean()
        axis = F.normalize(mu, dim=0, eps=1.0e-8)
        spread = (d @ axis).square().mean() + 0.02 * var.mean() + 1.0e-16
        direction = torch.tanh((delta @ axis) * torch.rsqrt(spread))
        votes.append(torch.tanh(2.0 * magnitude) * (0.85 + 0.15 * direction))
    # A zero projection is the identity transform, including when explicitly
    # supplied against a nonzero bank. A missing vector represents no signal.
    return torch.stack(votes).mean() * (v.abs().sum() > 0)


def _shell(x):
    # Subtract the centre, including at the physical edge of the volume.
    return (27.0 * F.avg_pool3d(x[:, None], 3, 1, 1)[:, 0] - x) / 26.0


def _foreground(x):
    return (x[:, 1:].amax(1) - x[:, 0]).sigmoid()


def adjust(base, alt, a, b, score, strength=1.0):
    """Adjust only uncertain edema/background margins where views disagree.

    The vote combines local support and logit differences. Zero strength
    preserves the shared view fusion.
    """
    z = preliminary(base, alt, a, b, 0.0)
    bg, core, edema, et = z.unbind(1)
    amount = torch.as_tensor(score, device=base.device, dtype=base.dtype).reshape(())
    amount = (amount * strength).clamp(0.0, 1.0)
    pa, pb = _foreground(a), _foreground(b)
    sa, sb = _shell(pa), _shell(pb)
    # A view whose centre follows its neighbors is a more reliable local
    # reference. Use neighborhood evidence rather than amplifying the shift
    # from source to volume normalization in a predetermined direction.
    ra = torch.exp(-3.0 * (pa - sa).abs())
    rb = torch.exp(-3.0 * (pb - sb).abs())
    vote = (ra * (2.0 * sa - 1.0) + rb * (2.0 * sb - 1.0)) / (ra + rb)
    disagreement = (pa - pb).abs()
    uncertain = 1.0 - torch.tanh(0.5 * (edema - bg)).square()
    lead = (edema - torch.maximum(core, et)).relu().tanh()
    shift = 1.5 * amount * disagreement * uncertain * lead * vote
    return torch.stack((bg - shift, core, edema, et), 1)
