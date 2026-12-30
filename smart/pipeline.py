"""Frozen student inference, cohort calibration and inference-time ablations."""

import hashlib
import json
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import torch

from . import calibration, integrity, normalization, style
from .connectivity import connectivity_vote
from .fusion import logits, refine
from .model import Network
from .teacher import pseudo_mask

# Number of aligned views, original/mean blend, local support terms,
# normalization branch index and contribution of volume statistics.
FUSION = (8, 0.55, 4.5, 2.1, 1.7, 17, 51, 200, 0.48)
ARMS = ("full", "noCsH", "noIH", "noCnH", "noAug", "noStyle")


@contextmanager
def precision(tf32):
    old = torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32
    try:
        torch.backends.cudnn.allow_tf32 = tf32
        torch.backends.cuda.matmul.allow_tf32 = False
        yield
    finally:
        torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32 = old


def load_student(path, device):
    net = Network()
    net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=True)
    return normalization.attach(net.eval().requires_grad_(False).to(device))


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@dataclass
class Views:
    base: torch.Tensor
    alt: torch.Tensor
    a: torch.Tensor
    b: torch.Tensor
    h: torch.Tensor
    n: torch.Tensor
    features: torch.Tensor
    signal: float
    vector: list

    @property
    def c(self):
        return (self.a + self.b) * 0.5

    def descriptors(self):
        z = style.preliminary(self.base, self.alt, self.a, self.b, self.signal)
        return z, calibration.descriptor(self.features, z)


@torch.no_grad()
def aligned_views(net, x):
    """Invert all spatial flips before averaging logits and decoder features."""
    if x.ndim != 5 or x.shape[:2] != (1, 4):
        raise ValueError("Expected one four-channel volume")
    normalization.strength(net, 0.0)
    cache = {}

    def hook(module, inputs):
        cache["features"] = inputs[0]

    def collect(level):
        normalization.strength(net, level)
        c, h, n, t = 0.0, 0.0, 0.0, 0.0
        for j in range(8):
            axes = tuple(i + 2 for i in range(3) if j & (1 << i))
            u, v, w = net(x.flip(axes) if j else x, multi=True)
            if j:
                u, v, w = u.flip(axes), v.flip(axes), w.flip(axes)
            else:
                orig = u
            c, h, n = c + u, h + v, n + w
            t = t + (cache["features"].flip(axes) if j else cache["features"])
        return orig, c / 8, h / 8, n / 8, t / 8

    with precision(True):
        s = style.style_signal(net, x).item()
        vec = style.style_vector(net, x).cpu().tolist()
        handle = net.aux_dec1.last.register_forward_pre_hook(hook)
        try:
            raw, a, h0, n0, f0 = collect(0.0)
            vol, b, h1, n1, f1 = collect(1.0)
        finally:
            handle.remove()
            cache.clear()
            normalization.strength(net, 0.0)
        base = refine({1: raw, 8: a, 200: vol}, FUSION)
        alt = refine({1: raw, 8: a, 200: b}, FUSION)
    # Match the precision used to store aligned features during calibration.
    ft = ((f0 + f1) * 0.5).half().float()
    return Views(base, alt, a, b, (h0 + h1) * 0.5, (n0 + n1) * 0.5, ft, s, vec)


def fit(student, teacher, images, arm, device):
    """Fit one cohort calibrator using the fixed full student for pseudo-labels."""
    net = load_student(student, device)
    teacher_net = net if digest(student) == digest(teacher) else load_student(teacher, device)
    rows, ref = [], []
    with torch.no_grad(), precision(False):
        for x in images:
            if teacher_net is net:
                views = aligned_views(net, x)
                y = pseudo_mask(x, views) if arm != "noIH" else None
            else:
                y = pseudo_mask(x, aligned_views(teacher_net, x)) if arm != "noIH" else None
                views = aligned_views(net, x)
            ref.append(views.vector)
            if arm != "noIH":
                z, X = views.descriptors()
                n = views.c if arm == "noCnH" else views.n
                target, w = integrity.training_targets(z, views.c, views.h, n, y)
                keep = w > 0
                if keep.any():
                    rows.append((X.movedim(1, -1)[keep].contiguous(), target[keep], w[keep]))
                del z, X, target, w, keep
            del views, y
    if not ref:
        raise ValueError("Empty calibration subset")
    with precision(False):
        heads = {} if arm == "noIH" else {"ih": calibration.learn(rows)}
    return {
        "base": digest(student),
        "teacher": digest(teacher),
        "arm": arm,
        "reference": ref,
        "heads": heads,
    }


def load_calibration(path, student, arm):
    meta = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    if meta["base"] != digest(student) or meta["arm"] != arm:
        raise ValueError("Calibration and student must match the selected arm")
    if arm != "noIH" and len(meta["heads"]["ih"]["coef"]) != 37:
        raise ValueError("Expected 36 coefficients and an intercept")
    return meta


# Each supplementary readout uses the student trained for that specific arm.
READOUTS = {
    "retain-fusion": "noStyle",
    "replace-ih": "noIH",
    "replace-cnh": "noCnH",
    "mean-style": "full",
}


def validate_readout(arm, readout):
    if arm not in ARMS or (readout != "default" and READOUTS.get(readout) != arm):
        raise ValueError(f"Invalid combination of arm {arm!r} and readout {readout!r}")


def mean_style(reference):
    """Average the per-scan scores against the same fixed calibration bank."""
    return sum(float(style.style_score(v, reference)) for v in reference) / len(reference)


@torch.inference_mode()
def readout_logits(v, meta, readout="default"):
    """Apply the paper's main or supplementary decision rule to aligned views."""
    arm = meta["arm"]
    validate_readout(arm, readout)
    with precision(False):
        if arm == "noStyle" and readout == "default":
            z = v.base
        else:
            ref = meta["reference"]
            strength = (
                mean_style(ref) if readout == "mean-style" else style.style_score(v.vector, ref)
            )
            z = style.adjust(v.base, v.alt, v.a, v.b, strength, 1.0)

        i = torch.zeros_like(z[:, 0])
        if arm != "noIH" or readout == "replace-ih":
            if readout == "replace-ih":
                # No fitted IH in this arm. Use the main head for both inputs.
                h = v.c
                logit = integrity.core_log_odds(h)
            else:
                # The regional descriptors always use the preliminary fusion,
                # including when only H1 is used for the main prediction.
                _, X = v.descriptors()
                logit = calibration.score(X, meta["heads"]["ih"])
                h = v.h
            plain = integrity.integrity_vote(z, v.c, h)
            mod = integrity.modulate(z, plain, logit, 1.0) - plain
            i = 2.0 * (plain + 0.8 * mod)
        j = torch.zeros_like(i)
        if arm != "noCnH" or readout == "replace-cnh":
            n = v.c if readout == "replace-cnh" else v.n
            j = connectivity_vote(z, v.c, n)
        return logits(z, i, j, (1.0, 1.0))


def outputs(y, wt_probs=False):
    """Use final logits for both the hard labels and optional WT probabilities."""
    if not torch.isfinite(y).all():
        raise FloatingPointError("Non-finite segmentation logits")
    mask = y.argmax(1)[0].byte().cpu().numpy()
    prob = None
    if wt_probs:
        prob = y.float().softmax(1)[0, 1:].sum(0).clamp(0, 1).cpu().numpy()
    return mask, prob


@torch.inference_mode()
def predict(net, x, meta, readout="default"):
    y = readout_logits(aligned_views(net, x), meta, readout)
    return outputs(y)[0]
