"""Tests for the offline calibrator of the prototype (code/scheduling/prototype/calibration/): the quality-failure
rule, the three-path Learn-Then-Test selection of Chapter 3 (checked against the chapter's numbers and against the
Appendix B simulation in code/analysis/ltt_sim.py), and the development presets (re-derived from the pilot's
records)."""
import csv
import importlib.util
import math
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code/scheduling/prototype"))
sys.path.insert(0, str(ROOT / "code/analysis"))
sys.path.insert(0, str(ROOT / "code/colab"))

from calibration import development_presets as presets  # noqa: E402
from calibration import learn_then_test as ltt  # noqa: E402
from calibration.failure_rule import WER_CEILING, excess_failure, fails, quality_floors  # noqa: E402

EXP034 = ROOT / "research/experiments/EXP-034-invariant-residual/results/quality.csv"


def exp034_rows():
    with open(EXP034, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def exp034_records(rows, s_min, u_min):
    """Calibration records (k = 4 only) from the pilot's per-input outcomes, as Algorithm 'Recording the outcomes of
    one input' stores them. W8 is the released system, CPH8 the teacher payload, CPQH the projection."""
    def failed(r, arm):
        return fails(r[f"wer_{arm}"], r[f"similarity_{arm}"], r[f"utmos_{arm}"], s_min, u_min)
    return [{"prompt_snr": float(r["prompt_snr"]), "r": {4: float(r["r"])}, "fails_teacher": {4: failed(r, "CPH8")},
             "fails_projection": {4: failed(r, "CPQH")}, "fails_released": failed(r, "W8")} for r in rows]


class FailureRuleTests(unittest.TestCase):
    def test_rule_and_excess_indicator(self):
        self.assertEqual(WER_CEILING, 0.125)
        self.assertFalse(fails(0.125, 0.85, 3.5, 0.8482, 3.4031))         # at the ceiling: passes
        self.assertTrue(fails(0.126, 0.95, 4.0, 0.8482, 3.4031))
        self.assertTrue(fails(0.0, 0.80, 4.0, 0.8482, 3.4031))
        self.assertTrue(fails(0.0, 0.95, 3.0, 0.8482, 3.4031))
        self.assertEqual([excess_failure(a, b) for a, b in ((1, 0), (1, 1), (0, 0), (0, 1))], [1, 0, 0, 0])

    @unittest.skipUnless(EXP034.exists(), "EXP-034 records not present")
    def test_floors_match_appendix_a(self):
        clean = [r for r in exp034_rows() if r["condition"] == "clean"]
        s_min, u_min = quality_floors([r["similarity_W8"] for r in clean], [r["utmos_W8"] for r in clean])
        self.assertEqual((round(s_min, 4), round(u_min, 4)), (0.8482, 3.4031))


class LearnThenTestTests(unittest.TestCase):
    def test_numbers_of_chapter_3(self):
        self.assertEqual(ltt.LAMBDA_GRID[0], 0.0)
        self.assertEqual(ltt.LAMBDA_GRID[-1], 1.0)
        self.assertEqual(len(ltt.LAMBDA_GRID), 21)
        self.assertEqual((ltt.ALPHA, ltt.DELTA), (0.05, 0.10))
        self.assertEqual(ltt.minimum_calibration_size(), 67)                       # three paths
        self.assertEqual(ltt.minimum_calibration_size(n_paths=1), 45)             # a single path
        self.assertAlmostEqual(ltt.p_value(0, 30), 0.95 ** 30, places=12)
        table = {(75, 0.05): 0, (75, 0.10): 2, (100, 0.05): 0, (100, 0.10): 4, (200, 0.05): 4, (200, 0.10): 12,
                 (300, 0.05): 7}                                                    # Table "calibration size"
        for (n, alpha), most in table.items():
            self.assertEqual(ltt.max_accepted_failures(n, alpha), most, (n, alpha))
        self.assertEqual(ltt.max_accepted_failures(50, 0.05), -1)                 # nothing can be accepted at n = 50

    def test_exact_binomial_tail(self):
        for k, n, p in ((4, 200, 0.05), (1, 30, 0.15), (12, 200, 0.10)):
            exact = sum(math.comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(k + 1))
            self.assertAlmostEqual(ltt.binomial_cdf(k, n, p), exact, places=12)
        self.assertAlmostEqual(ltt.p_value(4, 200), 0.026446800009, places=10)
        self.assertAlmostEqual(ltt.p_value(5, 200), 0.062342495042, places=10)

    def test_fixed_sequence_stops_and_selects_cheapest_path(self):
        def rec(r2, f2, r4, f4, ref=False):
            # the teacher payload of path k fails when f_k; the projection never fails
            return {"prompt_snr": 30.0, "r": {2: r2, 4: r4, 6: 0.1}, "fails_teacher": {2: f2, 4: f4, 6: False},
                    "fails_projection": {2: True, 4: False, 6: False}, "fails_released": ref}
        records = [rec(0.5, False, 0.2, False)] * 100 + [rec(0.5, False, 0.6, True)] * 100
        res = ltt.select_path_and_threshold(records)
        # k = 2: the projection fails on every input at every lambda below 0.5 -> rejected at lambda_1.
        # k = 4: teacher payloads at r = 0.6 fail once lambda >= 0.6 -> last accepted lambda is 0.55.
        self.assertEqual((res["path"], res["lambda_r"], res["passes"]), (4, 0.55, 13))
        self.assertIsNone(res["per_path"][2]["lambda_r"])
        self.assertEqual(len(res["per_path"][2]["tests"]), 1)
        self.assertEqual(res["per_path"][6]["lambda_r"], 1.0)
        self.assertIsNone(ltt.select_path_and_threshold(records[:50]))            # n = 50 < 67: released system
        self.assertEqual(ltt.select_path_and_threshold([rec(0.5, False, 0.2, False, ref=True)] * 70)["path"], 2)

    @unittest.skipUnless(importlib.util.find_spec("scipy"), "SciPy not installed (needed by ltt_sim.py)")
    def test_agrees_with_the_appendix_b_simulation(self):
        import ltt_sim

        rng = np.random.default_rng(2026)
        pop = ltt_sim.population(4000, rng)
        for start in range(0, 4000, 400):
            idx = np.arange(start, start + 200)
            records = [{"prompt_snr": float(pop["snr"][i]), "r": {k: float(pop["r"][k][i]) for k in ltt_sim.PATHS},
                        "fails_teacher": {k: bool(pop["f_teach"][k][i]) for k in ltt_sim.PATHS},
                        "fails_projection": {k: bool(pop["f_proj"][k][i]) for k in ltt_sim.PATHS},
                        "fails_released": bool(pop["f_ref"][i])} for i in idx]
            ours = ltt.select_path_and_threshold(records)
            k_sim, lam_sim = ltt_sim.ltt_select(pop, idx)
            self.assertEqual((ours["path"], ours["lambda_r"]) if ours else (None, None), (k_sim, lam_sim))

    @unittest.skipUnless(EXP034.exists(), "EXP-034 records not present")
    def test_pilot_records_on_one_path(self):
        """On the pilot's 240 k = 4 records the excess-failure rate lies near alpha (9/240 at lambda = 0, 14/240 at
        lambda = 1; Appendix B's 0.0370 and 0.0579 are from its jittered resampling of these rows), and the 30
        speakers are below the 67 needed, so Learn-Then-Test selects nothing (the released system would be used)."""
        rows = exp034_rows()
        clean = [r for r in rows if r["condition"] == "clean"]
        s_min, u_min = quality_floors([r["similarity_W8"] for r in clean], [r["utmos_W8"] for r in clean])
        records = exp034_records(rows, s_min, u_min)
        self.assertEqual(len(records), 240)
        self.assertEqual(ltt.count_excess_failures(records, 4, 0.0), 9)
        self.assertEqual(ltt.count_excess_failures(records, 4, 1.0), 14)
        one_per_speaker = list({r["utt_id"]: rec for r, rec in zip(rows, records)}.values())
        self.assertEqual(len(one_per_speaker), 30)
        self.assertIsNone(ltt.select_path_and_threshold(one_per_speaker, paths=(4,)))


class DevelopmentPresetTests(unittest.TestCase):
    def test_pilot_test_on_synthetic_rows(self):
        synth = [{"condition": "clean", "prompt_snr": 35.0, "r": 0.10 + 0.01 * i, "utmos_CPH8": 3.8, "utmos_CPQH": 3.8}
                 for i in range(30)]
        synth += [{"condition": "gauss25", "prompt_snr": 27.0, "r": 0.65, "utmos_CPH8": 1.5, "utmos_CPQH": 3.7}] * 10
        res = presets.calibrate_pilot_threshold(synth, alpha=0.15, delta=0.10)
        self.assertEqual(res["k_err"], 1)                         # n = 30, alpha = 0.15: one clean flag allowed
        self.assertAlmostEqual(res["lambda_r"], 0.38, places=6)
        self.assertAlmostEqual(ltt.binomial_cdf(1, 30, 0.15), presets.LAMBDA_R_PRESETS["ltt_15"]["p_value"], places=9)

    @unittest.skipUnless(EXP034.exists(), "EXP-034 records not present")
    def test_presets_reproduce_from_the_pilot_records(self):
        rows = exp034_rows()
        r15 = presets.calibrate_pilot_threshold(rows, alpha=0.15, delta=0.10)
        r10 = presets.calibrate_pilot_threshold(rows, alpha=0.10, delta=0.10)
        self.assertAlmostEqual(r15["lambda_r"], presets.LTT_15_LAMBDA_R, places=12)
        self.assertAlmostEqual(r10["lambda_r"], presets.LTT_10_LAMBDA_R, places=12)
        self.assertEqual((r15["k_err"], r10["k_err"]), (1, 0))
        self.assertAlmostEqual(r15["p_value"], presets.LAMBDA_R_PRESETS["ltt_15"]["p_value"], places=12)
        self.assertAlmostEqual(r10["p_value"], presets.LAMBDA_R_PRESETS["ltt_10"]["p_value"], places=12)

    def test_presets_are_labelled_as_development_thresholds(self):
        import run_invariant_residual as ir

        self.assertEqual(presets.EMPIRICAL_DEV_LAMBDA_R, ir.LAMBDA_R)
        self.assertEqual(presets.DEFAULT_LAMBDA_R, presets.LTT_15_LAMBDA_R)
        text = presets.describe_threshold(presets.DEFAULT_LAMBDA_R)
        self.assertIn("Development preset", text)
        self.assertIn("not the Chapter 3 calibrated threshold", text)
        self.assertIn("Custom", presets.describe_threshold(0.45))


if __name__ == "__main__":
    unittest.main()
