"""Tests for the prototype's schedule, backbone wiring and generation pipeline (code/scheduling/prototype/), its demo
inputs, server status and page. The pipeline tests replace the networks with a counting stand-in, so they check the
pass counts and the data flow of Chapter 3's generation algorithm without loading the model; the numerical match with
the earlier single-file engine on the real model (CPU) is recorded in
docs/progress/log/2026-12-05-prototype-modular-architecture.md."""
import importlib.util
import json
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
PROTOTYPE = ROOT / "code/scheduling/prototype"
sys.path.insert(0, str(PROTOTYPE))
sys.path.insert(0, str(ROOT / "code/colab"))

import examples as ex  # noqa: E402
import run_followup_tests as rf  # noqa: E402
import run_grid32_prelim as gl  # noqa: E402
import run_invariant_residual as ir  # noqa: E402
import run_method_comparison as mc  # noqa: E402
import schedule  # noqa: E402

HAS_TORCH = importlib.util.find_spec("torch") is not None


def speech_like(rng, n, sr):
    t = np.arange(n) / sr
    env = (np.sin(2 * np.pi * 2.3 * t) > 0).astype(np.float32) * 0.9 + 0.05
    return (0.3 * env * np.sin(2 * np.pi * 180 * t) * (1 + 0.3 * rng.normal(size=n))).astype(np.float32)


class ScheduleTests(unittest.TestCase):
    def test_grids_match_the_experiments(self):
        for a, b in zip(schedule.ROUTER_GRID, gl.sway_grid(8)):
            self.assertAlmostEqual(a, b)
        for a, b in zip(schedule.RELEASED_GRID, gl.sway_grid(16)):
            self.assertAlmostEqual(a, b)
        self.assertEqual(schedule.commit_time(4), ir.T_COMMIT)
        self.assertEqual(schedule.STUDENT_SCHEDULE[1:], [0.07612046748871326, 0.2928932188134524, 0.6173165676349102])

    def test_candidate_paths_meet_the_student_schedule(self):
        for k in schedule.CANDIDATE_PATHS:
            self.assertEqual(schedule.commit_time(k), schedule.finishing_taus(k)[0])     # tau_{k/2} = t_k exactly
            self.assertEqual(len(schedule.finishing_taus(k)), 4 - k // 2)
        self.assertEqual(schedule.commit_time(4), schedule.RELEASED_GRID[8])            # t_4 = t_8 of the released grid
        with self.assertRaises(ValueError):
            schedule.commit_time(3)

    def test_cost_identity(self):
        self.assertEqual([schedule.path_cost(k)["total"] for k in (2, 4, 6)], [10, 13, 16])
        for k in (2, 4, 6):
            self.assertEqual(schedule.path_cost(k)["total"], 1.5 * k + 7)
        self.assertEqual(schedule.RELEASED_PASSES, 21)
        self.assertEqual(schedule.PAPER_PASSES, 30)
        self.assertEqual(schedule.RELEASED_PASSES, mc.COST["W8"])
        self.assertEqual((ir.COST["SNR_R"], ir.COST["CPQH"], ir.COST["CPH8"]), (13, 13, 12))


class ExampleTests(unittest.TestCase):
    def test_development_speakers_with_experiment_seeds(self):
        items = ex.development_examples()
        self.assertEqual(len(items), 100)
        dev = json.loads((ROOT / "research/protocols/splits/development_manifest.json").read_text(encoding="utf-8"))
        self.assertEqual({it["utt_id"] for it in items}, {r["utt_id"] for r in dev})
        seeds = {r["utt_id"]: int(r["input_seed"]) for r in dev}
        self.assertTrue(all(it["input_seed"] == seeds[it["utt_id"]] for it in items))

    def test_degradations_are_the_experiments(self):
        x = speech_like(np.random.default_rng(23), 24000 * 3, 24000)
        for cond in ex.OFFLINE_CONDITIONS:
            np.testing.assert_array_equal(ex.degrade_prompt(x, 24000, cond, 17), ir.degrade(x, 24000, cond, 17))
        np.testing.assert_array_equal(ex.degrade_prompt(x, 24000, "clean", 5), x)
        np.testing.assert_array_equal(ex.degrade_prompt(x, 24000, "noisy15", 5), rf.add_gaussian(x, 15.0, 5))
        with self.assertRaises(ValueError):
            ex.degrade_prompt(x, 24000, "babble15", 17)


class CountingNetworks:
    """Stand-in for the released DMOInference object: deterministic networks that count their forward passes."""
    scale = 1.0

    def __init__(self):
        self.teacher_passes = 0
        self.student_passes = 0
        self.vocos = self

    def teacher(self, x, cond, text, time, mask, drop_audio_cond, drop_text):
        self.teacher_passes += 1
        return 0.5 * x * (1.0 + time) + (0.1 if drop_audio_cond else 0.4)

    def generator(self, x, cond, text, time, drop_audio_cond, drop_text):
        self.student_passes += 1
        return -0.2 * x + 0.05 * time

    def decode(self, mel):
        return mel.mean(dim=1)


@unittest.skipUnless(HAS_TORCH, "PyTorch not installed")
class PipelineTests(unittest.TestCase):
    """Chapter 3's checks before any experiment, on the stand-in networks."""

    def setUp(self):
        import torch

        from backbone import student, teacher
        import pipeline

        self.torch, self.student, self.teacher, self.pipeline = torch, student, teacher, pipeline
        g = torch.Generator().manual_seed(3)
        self.ctx = {"cond": None, "text_ids": None, "step_cond": torch.zeros(1, 50, 100), "prompt_len": 12,
                    "y0": torch.randn(1, 50, 100, generator=g), "seed": 7, "frames": 38}

    def router(self, snr):
        p = self.pipeline.Pipeline.__new__(self.pipeline.Pipeline)   # no model load
        p.tts, p.torch = CountingNetworks(), self.torch
        p.prepare = lambda *a, **kw: dict(self.ctx, prompt_snr=snr)
        return p

    def test_forward_passes_match_the_cost_identity(self):
        for k in schedule.CANDIDATE_PATHS:
            for lam in (0.0, 10.0):                                      # both payloads cost the same
                p = self.router(30.0)
                res = p.synthesize(None, 24000, "", "", k=k, lam_r=lam)
                self.assertEqual(p.tts.teacher_passes + p.tts.student_passes, schedule.path_cost(k)["total"])
                self.assertEqual(p.tts.teacher_passes, 2 * (k + 1))
                self.assertEqual(res["passes"], schedule.path_cost(k)["total"])
            self.assertEqual(res["choice"], "CPH8")
        p = self.router(30.0)
        res = p.synthesize(None, 24000, "", "", k=4, lam_r=0.0, compare_reference=True)
        self.assertEqual(res["choice"], "CPQH")
        self.assertEqual(p.tts.teacher_passes + p.tts.student_passes, 13 + 2 + 21)   # + teacher-payload finish + released
        self.assertEqual((res["unstabilized"]["passes"], res["reference"]["passes"]), (12, 21))

    def test_released_system_costs_21_passes(self):
        p = self.router(30.0)
        p.released_system(self.ctx)
        self.assertEqual((p.tts.teacher_passes, p.tts.student_passes), (18, 3))

    def test_six_step_run_passes_through_the_shorter_paths(self):
        tts, seen = CountingNetworks(), {}
        self.teacher.run_path(tts, self.ctx, schedule.ROUTER_GRID, 6, on_step=lambda i, t, e, s: seen.update({i: e}))
        for k in (2, 4):
            alone = self.teacher.run_path(CountingNetworks(), self.ctx, schedule.ROUTER_GRID, k)
            self.assertTrue(self.torch.equal(seen[k], alone))

    def test_endpoint_estimate_and_euler_steps(self):
        torch, tts, grid = self.torch, CountingNetworks(), schedule.ROUTER_GRID
        x = self.ctx["y0"].clone()
        for i in range(4):
            x = x + (grid[i + 1] - grid[i]) * self.teacher.guided_velocity(tts, self.ctx, x, grid[i])
        want = x + (1.0 - grid[4]) * self.teacher.guided_velocity(tts, self.ctx, x, grid[4])
        self.assertTrue(torch.equal(self.teacher.run_path(CountingNetworks(), self.ctx, grid, 4), want))
        v_c = tts.teacher(x, None, None, torch.tensor(0.5), None, False, False)
        v_u = tts.teacher(x, None, None, torch.tensor(0.5), None, True, True)
        torch.testing.assert_close(self.teacher.guided_velocity(tts, self.ctx, x, 0.5), v_c + 2.0 * (v_c - v_u))

    def test_draft_and_projected_payload(self):
        torch, tts = self.torch, CountingNetworks()
        s0 = self.student.draft(tts, self.ctx)
        eps = torch.randn(self.ctx["y0"].shape, generator=torch.Generator().manual_seed(self.ctx["seed"]))
        g_eps = tts.generator(eps, None, None, torch.tensor([0.0]), False, False)
        torch.testing.assert_close(s0, eps + g_eps)                        # s_0 = eps_0 + g(eps_0, 0)
        events = []
        p = self.router(15.0)                                              # gate closed: projection
        res = p.synthesize(None, 24000, "", "", k=4, lam_r=10.0, progress=events.append)
        self.assertEqual((res["choice"], res["trigger"]), ("CPQH", "snr"))
        self.assertEqual([e["phase"] for e in events],
                         ["prepared", "draft"] + ["teacher"] * 5 + ["handover", "student", "done"])
        self.assertIn("Ablation", res["risk_certificate"])                 # lambda = 10 is the SNR-only preset

    def test_prompt_text_rule(self):
        from backbone.conditioning import ensure_sentence_end

        self.assertEqual(ensure_sentence_end("Hello there"), "Hello there. ")
        self.assertEqual(ensure_sentence_end("Hello there."), "Hello there. ")
        self.assertEqual(ensure_sentence_end("Hello there. "), "Hello there. ")
        self.assertEqual(ensure_sentence_end("你好。"), "你好。")


@unittest.skipUnless(HAS_TORCH and importlib.util.find_spec("fastapi") and importlib.util.find_spec("uvicorn"),
                     "PyTorch, FastAPI or uvicorn not installed")
class ServerTests(unittest.TestCase):
    def test_status_and_recorded_examples(self):
        import server
        from calibration import development_presets as presets

        st = server.status()
        self.assertEqual((st["method"], st["path"], st["passes"], st["reference_passes"], st["paper_passes"]),
                         ("snr_invariant", 4, 13, 21, 30))
        self.assertEqual((st["teacher_passes"], st["draft_passes"], st["student_passes"]), (10, 1, 2))
        self.assertEqual(st["student_taus"], schedule.finishing_taus(4))
        self.assertAlmostEqual(st["default_lambda_r"], presets.DEFAULT_LAMBDA_R)
        self.assertIn("pink25", st["conditions"])
        if (ROOT / "research/experiments/EXP-034-invariant-residual/results/quality.csv").exists():
            self.assertEqual(len(server._recorded()), 30)
            self.assertAlmostEqual(st["risk_calibration"]["ltt_15"]["lambda_r"], presets.LTT_15_LAMBDA_R, places=12)
            self.assertAlmostEqual(st["risk_calibration"]["ltt_10"]["lambda_r"], presets.LTT_10_LAMBDA_R, places=12)


class InterfaceTests(unittest.TestCase):
    def test_page_uses_the_presentation_design_and_the_api(self):
        html = (PROTOTYPE / "web/index.html").read_text(encoding="utf-8")
        for token in ("--blue-grad", "--orange-grad", "--dark-grad", "Google+Sans+Flex", "/api/jobs", "/api/status",
                      "/api/examples", "SNR + Invariant Residual", "Learn-Then-Test", "CPH8", "CPQH", "EXP-034",
                      "lam_r"):
            self.assertIn(token, html)
        pres = (ROOT / "presentation/index.html").read_text(encoding="utf-8")
        for token in ("#0284C7", "#EA580C", "#F8FAFC"):
            self.assertIn(token, pres)
            self.assertIn(token, html)


if __name__ == "__main__":
    unittest.main()
