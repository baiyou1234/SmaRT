import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from smart import pipeline, style
from smart.__main__ import run


class ReadoutTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(123)
        self.ref = [[0.0] * 480, [1.0] * 480, [2.0] * 480]
        self.v = pipeline.Views(
            *(torch.randn(1, 4, 6, 6, 6) for _ in range(6)),
            torch.randn(1, 16, 6, 6, 6),
            0.25,
            [0.0] * 480,
        )
        self.v.base[:, 2] += 1
        self.v.base[:, 0] += 1
        self.meta = {
            "arm": "full",
            "heads": {"ih": {"coef": [0.0] * 37}},
            "reference": self.ref,
        }

    def logits(self, arm, readout):
        self.assertTrue(hasattr(pipeline, "readout_logits"), "Missing readout interface")
        return pipeline.readout_logits(self.v, dict(self.meta, arm=arm), readout)

    def test_full_mean_uses_calibration_scores(self):
        z = self.logits("full", "mean-style")
        v = self.v
        # The middle reference has zero deviation from the mean.
        alpha = sum(float(style.style_score(x, self.ref)) for x in self.ref) / 3
        expected = style.adjust(v.base, v.alt, v.a, v.b, alpha)
        torch.testing.assert_close(z[:, 0], expected[:, 0], atol=1e-7, rtol=0)
        self.assertFalse(torch.equal(z[:, 0], self.logits("full", "default")[:, 0]))

    def test_style_ablation_retains_dual_fusion_only_when_requested(self):
        default = self.logits("noStyle", "default")
        fused = self.logits("noStyle", "retain-fusion")
        self.assertTrue(torch.equal(default[:, 0], self.v.base[:, 0]))
        self.assertFalse(torch.equal(fused[:, 0], default[:, 0]))
        self.assertTrue(torch.equal(fused, self.logits("full", "default")))

    def test_replacement_uses_main_head_only_for_missing_branch(self):
        for arm, readout, field in (
            ("noIH", "replace-ih", "h"),
            ("noCnH", "replace-cnh", "n"),
        ):
            with self.subTest(arm=arm):
                if arm == "noIH":
                    self.meta["heads"] = {}
                else:
                    self.meta["heads"] = {"ih": {"coef": [0.0] * 37}}
                z = self.logits(arm, readout)
                baseline = self.logits(arm, "default")
                # A substitute may change the core margin but not ET/WT membership.
                self.assertGreater(float((z - baseline).abs().max()), 0)
                self.assertTrue(torch.equal(z[:, [0, 3]], baseline[:, [0, 3]]))
                self.assertTrue(torch.equal(z[:, 1:3].amax(1), baseline[:, 1:3].amax(1)))
                getattr(self.v, field).fill_(9)
                self.assertTrue(torch.equal(z, self.logits(arm, readout)))

    def test_invalid_readout_rejected(self):
        for name in ("replace-cnh", "replace-ih", "retain-fusion", "other"):
            with self.assertRaises(ValueError):
                self.logits("full", name)
        with self.assertRaises(ValueError):
            self.logits("noStyle", "mean-style")

    def test_output_includes_all_three_foreground_probabilities(self):
        self.assertTrue(hasattr(pipeline, "outputs"))
        y = torch.zeros(1, 4, 2, 2, 2)
        y[:, 3, 0] = np.log(3.0)
        mask, prob = pipeline.outputs(y, True)
        self.assertEqual(mask.dtype, np.uint8)
        self.assertEqual(prob.dtype, np.float32)
        np.testing.assert_allclose(prob[0], 5 / 6)
        np.testing.assert_allclose(prob[1], 0.75)
        self.assertTrue((mask[0] == 3).all() and (mask[1] == 0).all())
        self.assertIsNone(pipeline.outputs(y, False)[1])

    def test_cli_rejects_invalid_combinations_before_opening_files(self):
        import contextlib
        import io

        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "pred"
            for opt in (["--readout", "mean-style"], ["--wt-probs", str(out)]):
                with (
                    contextlib.redirect_stderr(io.StringIO()),
                    self.assertRaises(SystemExit),
                ):
                    run(
                        [
                            "predict",
                            "--images",
                            td,
                            "--source",
                            "missing",
                            "--out",
                            str(out),
                            *opt,
                        ]
                    )
                self.assertFalse(out.exists())


class FigureTest(unittest.TestCase):
    def test_threshold_is_strict_and_mask_is_fixed(self):
        from smart.figures import slice_errors

        y = np.array([[0, 1], [0, 2]])
        g = np.array([[1, 0], [0, 1]])
        p = np.array([[0.25, 0.50], [0.0, 1.0]])
        _, row = slice_errors(y, g, p, 50)
        self.assertEqual(row, {"TP": 1, "FP": 0, "FN": 1, "uncertain": 1})
        _, row = slice_errors(y, g, p, 100)
        self.assertEqual(row, {"TP": 1, "FP": 1, "FN": 1, "uncertain": 0})

    def test_pooled_reliability_includes_one_and_ignores_zero_input(self):
        from smart.figures import Reliability

        stats = Reliability()
        stats.update(np.array([0.0, 0.5, 1.0]), np.array([0, 0, 3]), np.ones(3, bool))
        stats.update(np.array([0.0, 0.8]), np.array([1, 0]), np.array([True, False]))
        report = stats.summary()
        self.assertEqual(report["n"], [2, 0, 0, 0, 0, 1, 0, 0, 0, 1])
        self.assertIsNone(report["x"][1])
        self.assertAlmostEqual(report["ece"], 0.375)
        self.assertAlmostEqual(report["brier"], 0.3125)
        self.assertTrue(json.dumps(report, allow_nan=False))
        with self.assertRaises(ValueError):
            stats.update(np.array([np.nan]), np.array([0]), np.ones(1, bool))
        with self.assertRaises(ValueError):
            Reliability().summary()


class SourceTest(unittest.TestCase):
    def test_augmentation_is_seeded_per_case_and_does_not_touch_labels(self):
        from smart import training

        self.assertTrue(hasattr(training, "source_transform"))
        original = torch.linspace(0, 1, 4 * 8**3).reshape(4, 8, 8, 8)
        labels = torch.ones(8, 8, 8)
        transforms = [training.source_transform(11) for _ in range(2)]
        changed = 0
        for _ in range(24):
            a, b = [t({"image": original.clone(), "label": labels.clone()}) for t in transforms]
            self.assertTrue(torch.equal(a["label"], labels))
            self.assertTrue(torch.equal(a["image"], b["image"]))
            changed += int(not torch.equal(a["image"], original))
        self.assertGreater(changed, 0)
        self.assertLess(changed, 24)

    def test_training_preset_and_opt_out(self):
        from smart.__main__ import parser

        p = parser()
        args = ["pretrain", "--images", "i", "--labels", "l", "--out", "o"]
        self.assertTrue(getattr(p.parse_args(args), "source_augment", False))
        self.assertFalse(p.parse_args(args + ["--no-source-augmentation"]).source_augment)


class FigureFlow(unittest.TestCase):
    def test_render_and_save_slice_counts_and_calibration(self):
        from smart import figures

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            y = np.zeros((128, 128, 128), dtype=np.uint8)
            y[54:61, 57:70, 62:72] = 2
            for d in ("images", "labels", "notta", "predictions", "notta_wt", "wt"):
                (root / d).mkdir()
            for arm in pipeline.ARMS[1:]:
                (root / arm / "wt").mkdir(parents=True)
                np.save(root / arm / "wt" / "case.npy", y.astype("f") / 2)
            np.save(root / "images" / "case.npy", np.stack([y] * 4).astype("f"))
            for sub in ["notta", "predictions", "labels"]:
                np.save(root / sub / "case.npy", y)
            for sub in ["notta_wt", "wt"]:
                np.save(root / sub / "case.npy", y.astype("f") / 2)
            out = root / "plot"
            figures.run(
                [
                    "--root",
                    str(root),
                    "--fig5-case",
                    "case",
                    "--fig6-case",
                    "case",
                    "--out",
                    str(out),
                ]
            )
            for name in ["fig5.pdf", "fig6.pdf"]:
                self.assertTrue((out / name).read_bytes().startswith(b"%PDF"))
            self.assertEqual(len((out / "fig5.csv").read_text().splitlines()), 9)
            report = json.loads((out / "calibration.json").read_text())
            self.assertEqual(report["SmaRT"]["ece"], 0)
            self.assertEqual(sum(report["SmaRT"]["n"]), 910)
            self.assertEqual(report["NoTTA"]["brier"], 0)
            with self.assertRaises(FileExistsError):
                figures.run(["--root", str(root), "--out", str(out)])


if __name__ == "__main__":
    unittest.main()
