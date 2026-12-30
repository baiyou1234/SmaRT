"""CPU checks using small synthetic grids and temporary checkpoints."""

import copy
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from smart import calibration, data, metrics, pipeline, style, training
from smart.__main__ import run
from smart.model import build, connectivity
from smart.source import UNet3d


class RegionTests(unittest.TestCase):
    def test_empty_and_missed(self):
        empty = np.zeros((5, 5, 5), dtype=np.uint8)
        y = empty.copy()
        y[2, 2, 2] = 1
        y[1, 1, 1] = 3
        missed = list(metrics.metrics(empty, y))
        self.assertEqual([r["fn"] for r in missed], [1, 2, 2])
        self.assertEqual([r["sensitivity"] for r in missed], [0, 0, 0])
        both = list(metrics.metrics(empty, empty))
        self.assertEqual(both[0]["dice"], 1)
        self.assertIsNone(both[0]["sensitivity"])
        self.assertIsNone(missed[0]["hd95"])
        summary = list(metrics.summarize(missed + both + list(metrics.metrics(y, y))))
        self.assertEqual(summary[0]["sensitivity"], 0.5)
        self.assertEqual(summary[0]["hd95_n"], 1)
        self.assertEqual(summary[0]["both_empty"], 1)
        self.assertEqual(summary[0]["misses"], 1)

    def test_surface_and_batch_dimension(self):
        a = np.ones((7, 7, 7), bool)
        b = a.copy()
        b[2:5, 2:5, 2:5] = False
        self.assertEqual(metrics.surface_hd95(a, b), 1.0)
        with self.assertRaises(ValueError):
            metrics.surface_hd95(a[None], b[None])

    def test_label_map(self):
        values = np.arange(5)
        with self.assertRaises(ValueError):
            data.label_map(values, [0, 1, 2, 3])
        self.assertEqual(data.label_map(values, [0, 3, 1, 1, 2]).tolist(), [0, 3, 1, 1, 2])

    def test_overlap(self):
        gt = np.array([[[1, 2, 3, 3, 0]]])
        pred = np.array([[[0, 2, 3, 2, 3]]])
        for row in metrics.metrics(pred, gt):
            self.assertAlmostEqual(row["dice"], 2 * row["iou"] / (1 + row["iou"]))
        self.assertEqual(next(metrics.metrics(pred, gt))["sensitivity"], 0.5)

    def test_calibration_subset(self):
        for n in (60, 99):
            names = [f"case-{i}" for i in range(n)]
            cohort = data.calibration_ids(names)
            self.assertEqual(len(cohort), n // 3)
            self.assertEqual(cohort, data.calibration_ids(names[::-1]))

    def test_case_sets(self):
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            (root / "pred").mkdir()
            (root / "gt").mkdir()
            for key, folder in [("a", "pred"), ("b", "gt")]:
                data.save_array(root / folder, key, np.zeros((2,) * 3))
            with self.assertRaises(ValueError):
                run(
                    [
                        "evaluate",
                        "--predictions",
                        str(root / "pred"),
                        "--labels",
                        str(root / "gt"),
                        "--out",
                        str(root / "scores"),
                    ]
                )


class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        torch.manual_seed(42)

    def test_calibration(self):
        x = torch.randn(80, 36)
        head = calibration.learn([(x, (x[:, 0] > 0).float(), torch.ones(80))])
        self.assertLess(head["loss"], head["initial"])
        self.assertEqual(len(head["coef"]), 37)
        self.assertEqual(float(style.style_score(torch.zeros(480), torch.randn(2, 480))), 0.0)
        with tempfile.TemporaryDirectory() as root:
            student = Path(root) / "weights.pt"
            student.write_bytes(b"test")
            file = Path(root) / "calibration.json"
            file.write_text(json.dumps({"arm": "full", "base": "wrong"}))
            with self.assertRaises(ValueError):
                pipeline.load_calibration(file, student, "full")

    def test_components(self):
        pred = torch.zeros(1, 4, 6, 6, 6)
        pred[:, 0] = 0.5
        pred[0, 1, 1, 1, 1] = 1.0
        self.assertEqual(connectivity(pred).item(), 0.0)
        pred[0, 1, 4, 1, 1] = 0.75
        self.assertAlmostEqual(connectivity(pred).item(), 2.25)

    def test_initialization_and_adaptation(self):
        with tempfile.TemporaryDirectory() as root:
            source = UNet3d(4, 4).eval()
            data_path = Path(root) / "source.pt"
            torch.save(source.state_dict(), data_path)
            student = build(data_path)
            x = torch.randn(1, 4, 32, 32, 32)
            with torch.no_grad():
                blocks, latent = source.enc(x)
                source_logits = source.aux_dec1(latent, blocks)
                for output in student(x, multi=True):
                    torch.testing.assert_close(output, source_logits)
            del source
            training.seed_all(42)
            options = training.configure(student, "full", "cpu")
            teacher = copy.deepcopy(student).requires_grad_(False)
            before = teacher.aux_dec1.last.weight.clone()
            loss = training.step(student, teacher, *options, x)
            self.assertTrue(np.isfinite(loss))
            after = student.aux_dec1.last.weight.detach()
            self.assertFalse(torch.equal(before, after))
            torch.testing.assert_close(teacher.aux_dec1.last.weight, before.lerp(after, 0.05))
            self.assertTrue(all(t.grad is None for t in teacher.parameters()))

    def test_training_arms(self):
        from smart.model import Network

        for arm in pipeline.ARMS:
            net = Network()
            # Match the trainable layers used by the adaptation optimizer.
            net.requires_grad_(False)
            for child in (net.aux_dec1.last, net.ih, net.cn, net.enc.style):
                child.requires_grad_(True)
            aug, coeff, _, head = training.configure(net, arm, "cpu")
            self.assertEqual(bool(head), arm != "noCsH")
            self.assertEqual(aug.w.requires_grad, arm != "noAug")
            self.assertEqual(net.ih.weight.requires_grad, arm != "noIH")
            self.assertEqual(net.cn.weight.requires_grad, arm != "noCnH")
            self.assertEqual(net.enc.style.fc.weight.requires_grad, arm != "noStyle")
            for i, name in enumerate(["noCsH", "noIH", "noCnH"]):
                self.assertEqual(coeff[i].item() == 0, arm == name)

    def test_source_backward(self):
        logits = torch.randn(2, 4, 8, 8, 8, requires_grad=True)
        labels = torch.randint(4, (2, 8, 8, 8))
        training.source_loss(logits, labels).backward()
        self.assertTrue(torch.isfinite(logits.grad).all())
        self.assertGreater(logits.grad.abs().sum().item(), 0.0)

    def test_view_alignment(self):
        from smart.model import Network

        net = Network()
        net = pipeline.normalization.attach(net.eval())
        x = torch.randn(1, 4, 32, 32, 32)
        with torch.no_grad():
            v = pipeline.aligned_views(net, x)
            self.assertEqual(len(v.vector), 480)
            self.assertEqual(v.descriptors()[1].shape, (1, 36, 32, 32, 32))
            mask = pipeline.predict(
                net,
                x,
                {"arm": "full", "reference": [v.vector], "heads": {"ih": {"coef": [0.0] * 37}}},
            )
            self.assertEqual(mask.shape, (32, 32, 32))
            self.assertEqual(mask.dtype, np.uint8)
            self.assertEqual(len(net.aux_dec1.last._forward_pre_hooks), 0)


if __name__ == "__main__":
    unittest.main()
