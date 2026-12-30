"""Adapt the encoder and independent segmentation heads from a source U-Net."""

import copy

import numpy as np
import torch
from scipy import ndimage
from torch import nn
from torch.nn import functional as F

from .backbone import Decoder, Encoder, TAdaBN3D
from .source import UNet3d


class Network(nn.Module):
    def __init__(self):
        super().__init__()
        args = (4, 4, [16, 32, 64, 128, 256], [0, 0.5])

        self.enc = Encoder(*args)
        self.aux_dec1 = Decoder(*args, trilinear=True)
        self.ih = copy.deepcopy(self.aux_dec1.last)
        self.cn = copy.deepcopy(self.aux_dec1.last)

    def forward(self, x, raw=None, multi=False):
        # Style is taken from the original case, shared across its five views.
        s = self.enc.style(x if raw is None else raw)
        blocks = []
        for down in self.enc.down_path:
            x = down(x)
            blocks.append(x)
        for i, up in enumerate(self.aux_dec1.up_path):
            x = up(x, blocks[-i - 2], s)
        c = self.aux_dec1.last(x)

        if not multi:
            return c
        return c, self.ih(x), self.cn(x)


def build(checkpoint):
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)

    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(42)
        raw = UNet3d(in_chns=4, n_classes=4)
        raw.load_state_dict(state, strict=True)
        m = Network()

    # Mirror the source forward path, which uses the encoder and first decoder.
    wanted = {k for k in state if k.startswith(("enc.", "aux_dec1."))}
    transferred = set()
    for k, v in m.state_dict().items():
        if k.startswith(("enc.style.", "ih.", "cn.")) or ".fc_" in k or ".domain_mlp." in k:
            continue
        sk = k.replace(".gamma", ".weight").replace(".beta", ".bias")
        assert sk in wanted and sk not in transferred and v.shape == state[sk].shape
        v.copy_(state[sk])
        transferred.add(sk)
    assert transferred == wanted
    for mod in m.modules():
        if isinstance(mod, TAdaBN3D):
            nn.init.zeros_(mod.domain_mlp[2].weight)
            nn.init.zeros_(mod.domain_mlp[2].bias)
    for layer in m.aux_dec1.up_path:
        for h in (layer.fc_gamma, layer.fc_beta):
            nn.init.zeros_(h.weight)
            nn.init.zeros_(h.bias)

    m.ih.load_state_dict(m.aux_dec1.last.state_dict())
    m.cn.load_state_dict(m.aux_dec1.last.state_dict())
    assert len({h.weight.data_ptr() for h in (m.aux_dec1.last, m.ih, m.cn)}) == 3
    m.eval().requires_grad_(False)
    for mod in m.modules():
        if isinstance(mod, TAdaBN3D):
            mod.requires_grad_(True)
    for mod in [m.ih, m.cn, m.aux_dec1.last, m.enc.style] + [
        getattr(b, k) for b in m.aux_dec1.up_path for k in ["fc_gamma", "fc_beta"]
    ]:
        mod.requires_grad_(True)
    return m


# Each operation has a name, magnitude, activation probability and direction.
POLICY = [
    [("brightness", 0.30, 0.6, 1), ("solarize", 0.20, 0.4, -1)],
    [("equalize", 0.25, 0.6, 1), ("contrast", 0.2, 0.6, 1)],
    [("posterize", 0.35, 0.6, -1), ("equalize", 0.25, 0.5, 1)],
    [("contrast", 0.3, 0.6, -1), ("posterize", 0.2, 0.5, -1)],
    [("invert", 0.2, 0.3, -1), ("equalize", 0.2, 0.5, 1)],
    [("color", 0.25, 0.6, 1), ("contrast", 0.3, 0.5, 1)],
    [("solarize", 0.25, 0.4, -1), ("equalize", 0.2, 0.6, 1)],
    [("sharpness", 0.35, 0.6, 1), ("brightness", 0.2, 0.6, -1)],
    [("color", 0.25, 0.6, -1), ("brightness", 0.25, 0.5, 1)],
    [("contrast", 0.25, 0.5, 1), ("sharpness", 0.2, 0.6, -1)],
    [("posterize", 0.15, 0.6, -1), ("sharpness", 0.40, 0.5, 1)],
]


class Augment(nn.Module):
    def __init__(self):
        super().__init__()
        self.w = nn.Parameter(torch.zeros(11))
        self.m = nn.Parameter(
            torch.logit(torch.tensor([[o[1] for o in pair] for pair in POLICY]))
        )
        self.p = nn.Parameter(
            torch.logit(torch.tensor([[o[2] for o in pair] for pair in POLICY]))
        )

    def op(self, z, mask, name, sign, m):
        # Bounded, continuously blended magnitude for discrete operators.
        if name == "brightness":
            return z * (1 + sign * 0.5 * m)
        if name == "contrast":
            return 0.5 + (z - 0.5) * (1 + sign * 0.5 * m)
        if name == "color":
            mu = z.mean(1, keepdim=True)
            return z + sign * m * 0.5 * (z - mu)
        if name == "sharpness":
            return z + sign * m * (z - F.avg_pool3d(z, 3, 1, 1))
        if name == "solarize":
            target = torch.where(z > 0.8, 1 - z, z)
        elif name == "invert":
            target = 1 - z
        elif name == "posterize":
            target = (z * 15).round() / 15
        elif name == "equalize":
            with torch.no_grad():
                idx = (z * 255).round().clamp(0, 255).long().flatten(2)
                hist = z.new_zeros((1, 4, 256)).scatter_add_(2, idx, mask.flatten(2).float())
                cdf = hist.cumsum(-1) / hist.sum(-1, keepdim=True).clamp_min(1.0)
                target = cdf.gather(-1, idx).view_as(z)
        else:
            raise ValueError(name)
        return z + m * (target - z)

    def forward(self, x, indices):
        mask = x != 0
        mn = x.amin((2, 3, 4), keepdim=True)
        span = (x.amax((2, 3, 4), keepdim=True) - mn).clamp_min(1e-6)
        v = (x - mn) / span
        m, p = self.m.sigmoid(), self.p.sigmoid()
        u = torch.rand((5, 2), device=x.device)
        gates = (u < p[indices]).float()
        # Straight-through Bernoulli: hard forward decisions, dp in backward.
        g = gates + (p[indices] - p[indices].detach())
        views = []
        for i, k in enumerate(indices):
            z = v
            for j, (name, _, _, sign) in enumerate(POLICY[k]):
                t = self.op(z, mask, name, sign, m[k, j]).clamp(0, 1)
                z = torch.where(mask, z + g[i, j] * (t - z), v)
            views.append(torch.where(mask, z * span + mn, 0))
        return torch.cat(views), self.w[indices].softmax(0), gates.detach()


def regions(p):
    return torch.stack((p[:, 3], p[:, 1] + p[:, 3], p[:, 1:].sum(1)), 1)


def connectivity(prob):
    # 26-connected non-background predictions, anchor by summed confidence
    # Detach only the discrete partition and the centroid.
    conf = prob[:, 1:].amax(1)
    mask = (conf > prob[:, 0]).detach().cpu().numpy()
    cf = conf.detach().cpu().numpy()
    losses = []
    for i, fg in enumerate(mask):
        xyz = np.argwhere(fg)
        if not len(xyz):
            losses.append(conf[i, 0, 0, 0] * 0)
            continue
        cut = tuple(slice(a, b) for a, b in zip(xyz.min(0), xyz.max(0) + 1))
        cc, n = ndimage.label(fg[cut], structure=np.ones((3, 3, 3), bool))
        if n == 1:
            losses.append(conf[i, 0, 0, 0] * 0)
            continue
        ids = cc[fg[cut]]
        scores = np.bincount(ids, weights=cf[i][cut][fg[cut]])[1:]
        first = ids == scores.argmax() + 1
        rest = xyz[~first]
        ds = np.linalg.norm(rest - xyz[first].mean(0), axis=1).astype("float32")
        ix = torch.as_tensor(np.ravel_multi_index(rest.T, fg.shape), device=prob.device)
        losses.append(
            (
                conf[i].flatten().index_select(0, ix) * torch.as_tensor(ds, device=prob.device)
            ).mean()
        )
    return torch.stack(losses)


def losses(z, target):
    c, i, n = [t.float().softmax(1) for t in z]
    a, b = regions(c), regions(target.detach())
    axes = (2, 3, 4)
    dice = 1 - (2 * (a * b).sum(axes) + 1e-5) / (
        a.square().sum(axes) + b.square().sum(axes) + 1e-5
    )
    den = a.square().sum(axes) + b.square().sum(axes) + 1e-5
    shortfall = ((b - a).relu().square() * b).sum(axes) / den
    surplus = ((a - b).relu().square() * (1.0 - b)).sum(axes) / den
    dice = (
        dice
        + shortfall * torch.tensor([1.82, 2.24, 0.399], device=a.device)
        + surplus * torch.tensor([0.35, 0.0, 0.0], device=a.device)
    )
    cs = (dice * torch.tensor([2.0, 2.0, 6.0], device=a.device)).sum(1) / 10
    pen = (i[:, 0] - i[:, 1:].amax(1)).relu()
    ih = F.avg_pool3d(pen[:, None], 3, 1, 1, count_include_pad=True).flatten(1).mean(1)
    return torch.stack((cs, ih, connectivity(n)), 1)
