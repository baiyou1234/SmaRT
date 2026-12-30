"""Supervised source training and unsupervised cohort adaptation."""

import copy
import random

import numpy as np
import torch
from torch.nn import functional as F

from .data import image, mask
from .model import Augment, build, losses
from .pipeline import ARMS, precision
from .source import UNet3d

RATES = {
    "style": 2e-7,
    "TAdaBN_enc": 1.75e-6,
    "TAdaBN_dec": 5.5e-8,
    "lastblock": 1.5e-6,
    "linear": 2.8e-7,
    "CsH": 3.8e-5,
    "IH": 2.5e-6,
    "CnH": 2.5e-6,
    "w": 3e-4,
    "p": 3e-4,
    "m": 3e-4,
}
HEAD_RATES = (1e-6, 3.8e-5, 4e-6, 1.5e-6)
LOSS_WEIGHTS = (1.0, 2.98, 0.000344)


def seed_all(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)


def source_loss(logits, y):
    ce = F.cross_entropy(logits, y, weight=logits.new_tensor([0.005, 8.0, 0.1, 0.5]))
    p = logits.softmax(dim=1)
    target = F.one_hot(y, num_classes=4).movedim(-1, 1).float()
    overlap = (p * target).sum((2, 3, 4))
    size = (p + target).sum((2, 3, 4))
    dice = 1.0 - ((2 * overlap + 1e-6) / (size + 1e-6)).mean()
    return 2 * ce + 3 * dice


def source_transform(seed):
    """Intensity transforms on one normalized four-channel source image."""
    from monai import transforms as T

    return T.Compose(
        [
            T.RandGaussianSmoothd(
                keys="image",
                prob=0.15,
                sigma_x=(0.5, 1.5),
                sigma_y=(0.5, 1.5),
                sigma_z=(0.5, 1.5),
            ),
            T.RandAdjustContrastd(keys="image", prob=0.15, gamma=(0.7, 1.3)),
        ]
    ).set_random_state(seed=seed)


def pretrain(images, labels, ids, device, epochs, batch_size, lr, seed, source_augment=True):
    """Train the source encoder and the primary decoder on labeled volumes."""
    seed_all(seed)
    net = UNet3d(4, 4).to(device)
    optim = torch.optim.AdamW(net.parameters(), lr=lr)
    transform = source_transform(seed) if source_augment else None

    def source_image(key):
        x = image(images, key, "cpu")
        if transform is not None:
            x = transform({"image": x[0]})["image"].as_tensor()[None]
        return x

    for epoch in range(epochs):
        order = np.random.default_rng(seed + epoch).permutation(ids)
        total = 0.0
        for i in range(0, len(order), batch_size):
            batch = order[i : i + batch_size]
            x = torch.cat([source_image(key) for key in batch]).to(device)
            y = torch.as_tensor(
                np.stack([mask(labels, k) for k in batch]),
                device=device,
                dtype=torch.long,
            )
            optim.zero_grad(set_to_none=True)
            skips, latent = net.enc(x)
            loss = source_loss(net.aux_dec1(latent, skips), y)
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite source loss")
            loss.backward()
            optim.step()
            total += loss.item() * len(batch)
        print(
            f"Source epoch {epoch + 1}/{epochs}, loss {total / len(ids):.6f}",
            flush=True,
        )
    return net.cpu().state_dict()


def group(k):
    if k.startswith("enc.style."):
        return "style"
    if k.startswith("aux_dec1.last."):
        return "CsH"
    if k.startswith("ih."):
        return "IH"
    if k.startswith("cn."):
        return "CnH"
    if k.startswith("aux_dec1.up_path.3."):
        return "lastblock"
    if ".fc_" in k:
        return "linear"
    assert ".conv_conv." in k and ("domain_mlp" in k or k.endswith((".gamma", ".beta"))), k
    return "TAdaBN_enc" if k.startswith("enc.") else "TAdaBN_dec"


def configure(net, arm, device):
    if arm not in ARMS:
        raise ValueError(arm)
    aug = Augment().to(device)
    components = {
        "noCsH": net.aux_dec1.last,
        "noIH": net.ih,
        "noCnH": net.cn,
        "noAug": aug,
    }
    coeff = torch.tensor(LOSS_WEIGHTS, device=device)
    if arm in components:
        components[arm].requires_grad_(False)
    if arm in ("noCsH", "noIH", "noCnH"):
        coeff[("noCsH", "noIH", "noCnH").index(arm)] = 0.0
    if arm == "noStyle":
        net.enc.style.requires_grad_(False)
        for up in net.aux_dec1.up_path:
            up.fc_gamma.requires_grad_(False)
            up.fc_beta.requires_grad_(False)
    groups = {k: [] for k in RATES}
    for name, p in net.named_parameters():
        if p.requires_grad:
            groups[group(name)].append(p)
    for name, p in aug.named_parameters():
        if p.requires_grad:
            groups[name].append(p)
    optim = torch.optim.AdamW(
        [
            {
                "params": ps,
                "lr": RATES[k],
                "weight_decay": 0.0 if k in ("w", "p", "m") else 0.01,
            }
            for k, ps in groups.items()
            if ps
        ]
    )
    return aug, coeff, optim, groups["CsH"]


def step(net, teacher, aug, coeff, optim, head, x):
    """One volume, five stochastic student views and a detached teacher."""
    with torch.no_grad():
        target = teacher(x).softmax(1)
    optim.zero_grad(set_to_none=True)
    if aug.w.requires_grad:
        batch, weights, _ = aug(x, random.sample(range(11), 5))
    else:
        batch, weights = x, x.new_ones(1)
    terms = losses(net(batch, raw=x, multi=True), target)
    loss = weights @ (terms @ coeff)
    if not torch.isfinite(loss):
        raise FloatingPointError("Non-finite adaptation loss")
    loss.backward()
    before = [p.detach().clone() for p in head]
    optim.step()
    with torch.no_grad():
        # Rescale each classifier row after AdamW, including its weight decay.
        scale = x.new_tensor(HEAD_RATES) / RATES["CsH"]
        for p, old in zip(head, before):
            p.copy_(old + (p - old) * scale.view(4, *([1] * (p.ndim - 1))))
        for p, t in zip(net.parameters(), teacher.parameters()):
            if p.requires_grad:
                t.lerp_(p, 0.05)
    return loss.item()


def adapt(source, images, ids, device, arm, epochs, seed):
    seed_all(seed)
    student = build(source).to(device)
    aug, coeff, optim, head = configure(student, arm, device)
    teacher = copy.deepcopy(student).eval().requires_grad_(False)
    with precision(True):
        for epoch in range(epochs):
            total = 0.0
            for index in np.random.default_rng(seed + epoch).permutation(len(ids)):
                x = image(images, ids[index], device)
                total += step(student, teacher, aug, coeff, optim, head, x)
            print(
                f"Adaptation pass {epoch + 1}/{epochs}, loss {total / len(ids):.6f}",
                flush=True,
            )
    return student.cpu().state_dict()
