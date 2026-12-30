import csv
import tempfile
import unittest
from pathlib import Path


class SupplementTest(unittest.TestCase):
    def test_equal_weight_across_regions_and_cohorts(self):
        from smart.supplement import combine

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for cohort, cases, dice in [("SSA", 60, [0.2, 0.4, 0.6]), ("PED", 99, [0.4, 0.8, 0.9])]:
                with (root / (cohort + ".csv")).open("w", newline="") as f:
                    w = csv.writer(f)
                    w.writerow(["region", "cases", "dice"])
                    for region, value in zip(("TC", "WT", "ET"), dice):
                        w.writerow([region, cases, value])
            result = combine(root / "SSA.csv", root / "PED.csv")
            self.assertAlmostEqual(result["ssa_dice"], 0.4)
            self.assertAlmostEqual(result["ped_dice"], 0.7)
            self.assertAlmostEqual(result["mean_dice"], 0.55)
            (root / "SSA.csv").write_text("region,dice\nET,0.9\nTC,0.8\n")
            with self.assertRaises(ValueError):
                combine(root / "SSA.csv", root / "PED.csv")

    def test_mixed_or_missing_cohorts_stop_before_prediction(self):
        from smart.supplement import run

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for ped in [root / "ped", root / "ssa"]:
                with self.assertRaises(ValueError):
                    run(
                        [
                            "--ssa",
                            str(root / "ssa"),
                            "--ped",
                            str(ped),
                            "--out",
                            str(root / "results"),
                        ]
                    )
                self.assertFalse((root / "results").exists())


if __name__ == "__main__":
    unittest.main()
