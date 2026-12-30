"""Fixed interpolation of source and volume statistics at evaluation time.
The adaptive residual stays active while normalization statistics remain fixed."""

import torch

from .backbone import TAdaBN3D


def _mix(module, inp, out):
    x = inp[0]
    a = module.mix
    src = torch.nn.functional.batch_norm(
        x, module.running_mean, module.running_var, module.gamma, module.beta, False, 0.0, 1e-5
    )
    mu = x.mean((2, 3, 4), keepdim=True)
    variance = x.var((2, 3, 4), unbiased=False, keepdim=True)
    indiv = (x - mu) * torch.rsqrt(variance + 1e-5)
    indiv = (
        indiv * module.gamma[None, :, None, None, None] + module.beta[None, :, None, None, None]
    )
    return out + a * (indiv - src)


def attach(net):
    for m in net.modules():
        if isinstance(m, TAdaBN3D):
            assert not hasattr(m, "mix")
            m.mix = 0.0
            m.register_forward_hook(_mix)
    return net


def strength(net, a):
    for m in net.modules():
        if isinstance(m, TAdaBN3D):
            m.mix = a
