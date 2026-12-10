"""Tests for the router components of the prototype (code/scheduling/prototype/router/): prompt SNR estimate, quantile
projection, invariant residual and routing rule. Each is checked against Chapter 3's stated properties and against
the code that produced the Tesla T4 records (code/colab/run_method_comparison.py, run_invariant_residual.py and
code/scheduling/sampler.py, whose functions are compiled from source so PyTorch is not needed)."""
import ast
import importlib.util
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code/scheduling/prototype"))
sys.path.insert(0, str(ROOT / "code/colab"))

import run_followup_tests as rf  # noqa: E402
import run_invariant_residual as ir  # noqa: E402
import run_method_comparison as mc  # noqa: E402
import schedule  # noqa: E402
from router import (PROJECTED_PAYLOAD, SNR_GATE_DB, TEACHER_PAYLOAD, band_residuals, decide,  # noqa: E402
                    estimate_prompt_snr, evaluate, invariant_residual, quantile_payload, quantile_projection)

SAMPLER = ROOT / "code/scheduling/sampler.py"


def sampler_function(name, namespace):
    """One function from code/scheduling/sampler.py, compiled without importing the module (which needs PyTorch)."""
    source = SAMPLER.read_text(encoding="utf-8")
    node = next(n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name == name)
    ns = dict(namespace)
    exec(compile("from typing import Dict, Tuple\n" + ast.get_source_segment(source, node), str(SAMPLER), "exec"), ns)
    return ns[name]


def speech_like(rng, n, sr):
    t = np.arange(n) / sr
    env = (np.sin(2 * np.pi * 2.3 * t) > 0).astype(np.float32) * 0.9 + 0.05
    return (0.3 * env * np.sin(2 * np.pi * 180 * t) * (1 + 0.3 * rng.normal(size=n))).astype(np.float32)


class PromptSnrTests(unittest.TestCase):
    def test_matches_the_thesis_sampler(self):
        ref = sampler_function("estimate_prompt_snr", {"np": np})
        rng = np.random.default_rng(0)
        for sr in (16000, 24000, 44100):
            clean = speech_like(rng, sr * 4, sr)
            for x in (clean, rf.add_gaussian(clean, 25.0, 7), rf.add_gaussian(clean, 15.0, 7), clean[: sr // 100]):
                self.assertEqual(estimate_prompt_snr(x, sr), ref(x, sample_rate=sr))
        self.assertEqual(estimate_prompt_snr(np.zeros(10, dtype=np.float32), 24000), 0.0)
        self.assertEqual(SNR_GATE_DB, ir.THETA)

    def test_noise_lowers_it(self):
        clean = speech_like(np.random.default_rng(1), 24000 * 4, 24000)
        snr = [estimate_prompt_snr(rf.add_gaussian(clean, db, 3), 24000) for db in (40, 25, 15)]
        self.assertGreater(snr[0], snr[1])
        self.assertGreater(snr[1], snr[2])


class QuantileProjectionTests(unittest.TestCase):
    def test_matches_the_experiment_runner(self):
        rng = np.random.default_rng(11)
        s0 = rng.normal(size=(1, 70, 100)).astype(np.float32)
        x1 = rng.normal(loc=0.4, scale=1.8, size=(1, 70, 100)).astype(np.float32)
        plen = 25
        # Q(x_hat_1, s_0) takes the teacher first, as in Chapter 3; the runner takes the draft first.
        np.testing.assert_allclose(quantile_projection(x1[0, plen:], s0[0, plen:]),
                                   mc.quantile_handover(s0[0, plen:], x1[0, plen:]))
        payload = quantile_payload(x1, s0, plen)
        np.testing.assert_allclose(payload, mc.quantile_payload(s0, x1, plen))
        np.testing.assert_array_equal(payload[:, :plen, :], s0[:, :plen, :])      # the draft's prompt frames

    def test_definition_on_one_band(self):
        """Appendix A's worked band: the draft's sorted values placed at the teacher's ranks."""
        s0 = np.array([[-3.8], [-1.2], [-4.0], [-2.1]])
        x1 = np.array([[-1.9], [-0.8], [-1.1], [-2.2]])
        np.testing.assert_allclose(quantile_projection(x1, s0)[:, 0], [-3.8, -1.2, -2.1, -4.0])

    def test_properties_of_proposition_invariance(self):
        rng = np.random.default_rng(12)
        s0, x1 = rng.normal(size=(45, 20)), rng.normal(size=(45, 20))
        q = quantile_projection(x1, s0)
        scale, shift = rng.uniform(0.5, 3.0, size=(1, 20)), rng.uniform(-5.0, 5.0, size=(1, 20))
        nu = rng.uniform(0.01, 1.0, size=(1, 20))
        np.testing.assert_allclose(quantile_projection(x1 * scale + shift, s0), q)            # G_2
        np.testing.assert_allclose(quantile_projection(0.5 * np.log(np.exp(2 * x1) + nu), s0), q)  # noise floor, G_3
        np.testing.assert_array_equal(np.sort(q, axis=0), np.sort(s0, axis=0))              # only draft values
        np.testing.assert_allclose(quantile_projection(s0, s0), s0)                          # Q(x, x) = x
        np.testing.assert_allclose(quantile_projection(np.exp(s0), s0), s0)                  # increasing map of s_0

    @unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch not installed")
    def test_torch_matches_numpy_and_the_runner(self):
        import torch

        g = torch.Generator().manual_seed(7)
        s0, x1, plen = torch.randn(1, 65, 100, generator=g), torch.randn(1, 65, 100, generator=g) * 1.5 + 0.2, 20
        torch.testing.assert_close(quantile_projection(x1[0, plen:], s0[0, plen:]),
                                   mc.quantile_handover(s0[0, plen:], x1[0, plen:]))
        torch.testing.assert_close(quantile_payload(x1, s0, plen), mc.quantile_payload(s0, x1, plen))
        np.testing.assert_allclose(quantile_projection(x1[0, plen:], s0[0, plen:]).numpy(),
                                   quantile_projection(x1[0, plen:].numpy(), s0[0, plen:].numpy()), rtol=1e-6)


class InvariantResidualTests(unittest.TestCase):
    def test_matches_the_experiment_runner(self):
        rng = np.random.default_rng(13)
        s0, x1 = rng.normal(size=(60, 100)), rng.normal(loc=0.3, scale=1.4, size=(60, 100))
        self.assertAlmostEqual(invariant_residual(x1, s0), ir.invariant_residual(x1, s0), places=12)

    def test_propositions_zero_residual_and_wasserstein(self):
        rng = np.random.default_rng(14)
        s0 = rng.normal(size=(50, 30))
        self.assertEqual(invariant_residual(s0, s0), 0.0)
        shuffled = np.stack([rng.permutation(s0[:, b]) for b in range(30)], axis=1)
        self.assertAlmostEqual(invariant_residual(shuffled, s0), 0.0, places=12)    # timing alone never raises r
        x1 = rng.normal(loc=0.5, size=(50, 30))
        w2 = sum(np.sum((np.sort(x1[:, b]) - np.sort(s0[:, b])) ** 2) for b in range(30))
        self.assertAlmostEqual(invariant_residual(x1, s0), np.sqrt(w2) / np.linalg.norm(x1), places=12)
        # Proposition: if the draft lies at or below the teacher, a noise floor leaves Q unchanged and raises the
        # numerator of r (not necessarily r itself, whose denominator also grows).
        above = np.abs(x1) + 4.0 + s0.max()
        noisy = 0.5 * np.log(np.exp(2 * above) + 0.5)
        np.testing.assert_allclose(quantile_projection(noisy, s0), quantile_projection(above, s0))
        self.assertGreater(np.linalg.norm(noisy - quantile_projection(noisy, s0)),
                           np.linalg.norm(above - quantile_projection(above, s0)))

    def test_band_diagnostic(self):
        rng = np.random.default_rng(15)
        bins = band_residuals(rng.normal(size=(40, 100)), rng.normal(size=(40, 100)), n_bins=8)
        self.assertEqual(len(bins), 8)
        self.assertTrue(all(v >= 0.0 for v in bins))

    @unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch not installed")
    def test_torch_inputs(self):
        import torch

        g = torch.Generator().manual_seed(8)
        s0, x1 = torch.randn(40, 100, generator=g), torch.randn(40, 100, generator=g) + 0.3
        self.assertAlmostEqual(invariant_residual(x1, s0), ir.invariant_residual(x1.numpy(), s0.numpy()), places=6)


class RoutingRuleTests(unittest.TestCase):
    def test_matches_the_experiment_policies(self):
        rng = np.random.default_rng(19)
        for _ in range(2000):
            snr, r = float(rng.uniform(5.0, 45.0)), float(rng.uniform(0.05, 0.95))
            lam = float(rng.choice([0.25, 0.3416, 0.5, 10.0]))
            self.assertEqual(decide(snr, r, lam), ir.choose("SNR_R", snr, r, 0.0, lam_r=lam))
            self.assertEqual(decide(snr, r, 10.0), ir.choose("SNR_ONLY", snr, r, 0.0))
        self.assertEqual((TEACHER_PAYLOAD, PROJECTED_PAYLOAD), (ir.A_ARM, ir.B_ARM))

    def test_strict_inequalities_and_monotone_routing(self):
        self.assertEqual(decide(20.0, 0.30, 0.30), TEACHER_PAYLOAD)          # S_hat = theta and r = lambda: teacher
        self.assertEqual(decide(19.99, 0.0, 1.0), PROJECTED_PAYLOAD)
        rng = np.random.default_rng(20)
        cases = [(float(rng.uniform(5, 45)), float(rng.uniform(0, 1))) for _ in range(500)]
        rates = [sum(decide(s, r, lam) == PROJECTED_PAYLOAD for s, r in cases) for lam in np.linspace(0, 1, 21)]
        self.assertEqual(rates, sorted(rates, reverse=True))                 # rho(k, lambda) never rises with lambda

    def test_evaluate_reports_trigger_and_cost_of_each_path(self):
        clean = evaluate(35.0, 0.22, 0.3416, r_trace={0: 0.4, 4: 0.22})
        self.assertEqual((clean["choice"], clean["flagged"], clean["trigger"]), (TEACHER_PAYLOAD, False, "none"))
        self.assertEqual((clean["path"], clean["passes"], clean["teacher_passes"], clean["student_passes"]),
                         (4, 13, 10, 2))
        self.assertAlmostEqual(clean["saving"], 1.0 - 13.0 / 21.0)
        self.assertAlmostEqual(clean["saving_vs_paper"], 1.0 - 13.0 / 30.0)
        self.assertEqual(evaluate(27.0, 0.65, 0.3416)["trigger"], "residual")
        self.assertEqual(evaluate(16.0, 0.20, 0.3416)["trigger"], "snr")
        self.assertEqual(evaluate(16.0, 0.65, 0.3416)["trigger"], "both")
        for k, passes in ((2, 10), (4, 13), (6, 16)):
            s = evaluate(30.0, 0.2, 0.3, k=k)
            self.assertEqual(s["passes"], passes)
            self.assertAlmostEqual(s["handover_time"], schedule.ROUTER_GRID[k])
            self.assertAlmostEqual(s["student_taus"][0], s["handover_time"])  # the student restarts where t_k is
        with self.assertRaises(ValueError):
            evaluate(30.0, 0.2, 0.3, k=3)


if __name__ == "__main__":
    unittest.main()
