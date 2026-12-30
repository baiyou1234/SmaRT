"""Command-line interface for a single cohort."""

import argparse
import json
from pathlib import Path

import torch

from . import data, metrics, pipeline, training


def positive(value):
    n = int(value)
    if n < 1:
        raise argparse.ArgumentTypeError("Expected a positive integer")
    return n


def parser():
    p = argparse.ArgumentParser(prog="python -m smart", description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    descriptions = {
        "prepare": "Resample BraTS images or annotations to the model grid.",
        "pretrain": "Train a source U-Net on labeled source images.",
        "adapt": "Update one student on an unlabeled target cohort.",
        "calibrate": "Fit style statistics and the integrity calibrator.",
        "predict": "Run the frozen student or a source-only baseline.",
        "evaluate": "Compute region metrics and valid counts from saved masks.",
    }
    for command, desc in descriptions.items():
        s = sub.add_parser(command, help=desc, description=desc)
        s.add_argument("--out", type=Path, required=True, help="New output path")
        s.add_argument(
            "--cases",
            type=Path,
            help="One ID per line. For calibrate, use these IDs instead of the default first third in hash order.",
        )
        if command == "prepare":
            s.add_argument("--root", type=Path, required=True)
            s.add_argument(
                "--labels",
                action="store_true",
                help="Prepare annotations instead of MRI",
            )
            s.add_argument(
                "--label-map",
                nargs="+",
                type=int,
                default=[0, 1, 2, 3],
                help="Output class for each raw label from zero upward",
            )
            continue
        if command in ("pretrain", "evaluate"):
            s.add_argument("--labels", type=Path, required=True)
        if command == "evaluate":
            s.add_argument("--predictions", type=Path, required=True)
            continue
        s.add_argument("--images", type=Path, required=True)
        s.add_argument("--device", default="cuda")
        if command in ("adapt", "pretrain"):
            s.add_argument("--epochs", type=positive, default=5 if command == "adapt" else 120)
            s.add_argument("--seed", type=int, default=42)
        if command == "pretrain":
            s.add_argument(
                "--no-source-augmentation",
                dest="source_augment",
                action="store_false",
                help="Disable the source training intensity transforms",
            )
            s.add_argument("--batch-size", type=positive, default=4)
            s.add_argument("--lr", type=float, default=0.001)
        else:
            s.add_argument("--arm", choices=pipeline.ARMS, default="full")
        if command == "adapt":
            s.add_argument("--source", type=Path, required=True)
        if command == "calibrate":
            s.add_argument("--student", type=Path, required=True)
            s.add_argument(
                "--teacher",
                type=Path,
                help="Full adapted student for generating pseudo-labels",
            )
        if command == "predict":
            model = s.add_mutually_exclusive_group(required=True)
            model.add_argument("--student", type=Path)
            model.add_argument("--source", type=Path, help="Run the NoTTA baseline")
            s.add_argument("--calibration", type=Path)
            s.add_argument("--readout", choices=["default", *pipeline.READOUTS], default="default")
            s.add_argument("--wt-probs", type=Path, help="New folder for WT probability volumes")
    return p


def run(args=None):
    p = parser()
    a = p.parse_args(args)
    cmd = a.command
    if a.out.exists():
        p.error(f"Output already exists: {a.out}")
    if cmd == "predict":
        if a.wt_probs and (a.wt_probs.exists() or a.wt_probs.resolve() == a.out.resolve()):
            p.error("Use a separate new directory for --wt-probs")
        if a.source and (a.calibration or a.arm != "full" or a.readout != "default"):
            p.error("Use --source alone for the NoTTA baseline")
        try:
            pipeline.validate_readout(a.arm, a.readout)
        except ValueError as error:
            p.error(str(error))
        if a.student and not a.calibration:
            p.error("--student requires --calibration")
    if cmd == "calibrate" and a.arm != "full" and not a.teacher:
        p.error("Supply the full student with --teacher for branch ablations")
    a.out.parent.mkdir(exist_ok=True, parents=True)
    if cmd == "prepare":
        ids = data.case_ids(a.root, a.cases, suffix="")
        a.out.mkdir()
        for k in ids:
            data.save_array(a.out, k, data.prepare_case(a.root / k, a.labels, a.label_map))
        return
    if cmd == "evaluate":
        ids = data.case_ids(a.labels, a.cases)
        if not a.cases and set(ids) != set(data.case_ids(a.predictions)):
            raise ValueError("Prediction and reference case lists differ")
        a.out.mkdir()
        metrics.evaluate(a.predictions, a.labels, ids, a.out)
        return
    ids = data.case_ids(a.images, a.cases)
    device = torch.device(a.device)
    if cmd in ("pretrain", "adapt"):
        if cmd == "pretrain":
            state = training.pretrain(
                a.images,
                a.labels,
                ids,
                device,
                a.epochs,
                a.batch_size,
                a.lr,
                a.seed,
                a.source_augment,
            )
        else:
            state = training.adapt(a.source, a.images, ids, device, a.arm, a.epochs, a.seed)
        with a.out.open("xb") as f:
            torch.save(state, f)
    elif cmd == "calibrate":
        if a.cases is None:
            ids = data.calibration_ids(ids)
        volumes = (data.image(a.images, k, device) for k in ids)
        meta = pipeline.fit(a.student, a.teacher or a.student, volumes, a.arm, device)
        with a.out.open("x", encoding="utf8") as f:
            json.dump(meta, f, allow_nan=False)
    else:
        if a.source:
            from .source import UNet3d

            net = UNet3d(4, 4)
            net.load_state_dict(torch.load(a.source, map_location="cpu", weights_only=True))
            net.eval().to(device)
        else:
            meta = pipeline.load_calibration(a.calibration, a.student, a.arm)
            net = pipeline.load_student(a.student, device)
        a.out.mkdir()
        if a.wt_probs:
            a.wt_probs.mkdir(parents=True)
        with torch.inference_mode(), pipeline.precision(True):
            for k in ids:
                x = data.image(a.images, k, device)
                if a.source:
                    blocks, latent = net.enc(x)
                    y = net.aux_dec1(latent, blocks)
                else:
                    y = pipeline.readout_logits(pipeline.aligned_views(net, x), meta, a.readout)
                pred, prob = pipeline.outputs(y, a.wt_probs is not None)
                data.save_array(a.out, k, pred)
                if a.wt_probs:
                    data.save_array(a.wt_probs, k, prob)
    print(f"{cmd}: {len(ids)} volumes, output {a.out}")


if __name__ == "__main__":
    run()
