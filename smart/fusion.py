"""Region support and the core/edema margin update."""

import torch
from torch.nn import functional as F


def context(z):
    p = F.avg_pool3d((z * 2.0).softmax(1), 4, stride=4)
    s = F.avg_pool3d(
        torch.stack((p[:, 1] + p[:, 3], p[:, 1:].sum(1)), 1), 5, 1, 2, count_include_pad=True
    )
    s = s / s.amax((2, 3, 4), keepdim=True).clamp_min(1e-6)
    return F.interpolate(s, size=z.shape[-3:], mode="trilinear", align_corners=False).unbind(1)


def refine(views, c):
    n, mix, core, et, wt, far, gain, mode, fraction = c
    z = views[n] if mix == 1 else (1.0 - mix) * views[1] + mix * views[n]
    z = (1.0 - fraction) * z + fraction * views[mode]
    t, w = context(z)
    s = (t + w) * 0.5
    support = (s / 0.6).clamp(max=1.0)
    adjust = core * support - gain * F.relu(1.0 - s / 0.6).square()
    fg = torch.stack((z[:, 1] + adjust, z[:, 2], z[:, 3] + adjust + et * support), 1)
    fg = fg + (z[:, 1:].amax(1, keepdim=True) - fg.amax(1, keepdim=True))
    change = wt * (w / 0.25).clamp(max=1.0) - far * F.relu(1.0 - w / 0.16).square()
    return torch.cat((z[:, :1], fg + change[:, None]), 1)


def logits(z, i, j, pair):
    bg, core, edema, et = z.unbind(1)
    peak = torch.maximum(core, edema)
    d = (core - edema) + (pair[0] * i + pair[1] * j)
    return torch.stack((bg, peak - (-d).relu(), peak - d.relu(), et), dim=1)


def prediction(z, i, j, pair):
    y = logits(z, i, j, pair)
    assert torch.isfinite(y).all()
    return y.argmax(1)[0].byte()
