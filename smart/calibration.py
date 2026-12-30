"""36-channel local descriptors and weighted logistic calibration."""

import numpy as np
import torch
import torch.nn.functional as F


def descriptor(ft, z):
    # Frozen decoder features, smoothed features and continuous local context
    local = F.avg_pool3d(ft, 3, 1, 1)
    p = (z * 3.0).softmax(1)
    y = torch.stack([p[:, 1] + p[:, 3], 1.0 - p[:, 0]], dim=1)
    y3 = F.avg_pool3d(y, 3, 1, 1)
    y7 = F.avg_pool3d(y3, 5, 1, 2)
    return torch.cat((ft, local, y3, y7), dim=1)


def score(X, head):
    w = X.new_tensor(head["coef"])
    return F.conv3d(X, w[:-1].reshape(1, -1, 1, 1, 1), w[-1:])[:, 0]


def learn(rows):
    if not rows:
        raise ValueError("No supported core or edema voxels in this calibration set.")
    x, y, w = [torch.cat(z, 0) for z in zip(*rows)]
    assert x.shape[0] == y.numel() == w.numel() and torch.isfinite(x).all() and w.sum() > 0
    assert y.min() >= 0 and y.max() <= 1
    w = w / w.sum()
    mu = w @ x
    sd = (w @ ((x - mu) ** 2)).sqrt().clamp_min(0.02)
    x = ((x - mu) / sd).contiguous()
    theta = torch.zeros(x.size(1) + 1, device=x.device, requires_grad=True)

    def objective():
        z = x @ theta[:-1] + theta[-1]
        return (
            w @ F.binary_cross_entropy_with_logits(z, y, reduction="none")
            + 0.001 * theta[:-1].square().sum()
        )

    initial = objective().item()
    opt = torch.optim.LBFGS(
        [theta], lr=0.8, max_iter=65, history_size=12, line_search_fn="strong_wolfe"
    )

    def closure():
        opt.zero_grad()
        loss = objective()
        loss.backward()
        return loss

    opt.step(closure)
    with torch.no_grad():
        score = objective().item()
        assert np.isfinite(score) and score < initial
        weight = theta[:-1] / sd
        coef = weight.tolist() + [(theta[-1] - weight @ mu).item()]
    return {
        "initial": initial,
        "loss": score,
        "n": int(y.numel()),
        "coef": coef,
        "steps": opt.state[theta]["n_iter"],
    }
