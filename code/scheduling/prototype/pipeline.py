"""The payload router during generation (Chapter 3, Algorithm "Risk-calibrated payload router during generation"),
assembled from the frozen backbone (backbone/) and the router (router/). CPU demonstration, not an evaluation tool.

    1. S_hat <- prompt SNR on the prompt waveform                            router/prompt_snr.py       no pass
    2. s_0 <- student draft from noise                                       backbone/student.py        1 pass
    3. k guided Euler steps on the 8-interval grid, x_hat_1 at t_k           backbone/teacher.py        2k + 2 passes
    4. Q(x_hat_1, s_0) and r(x_hat_1, s_0)                                   router/quantile_projection.py,
                                                                             router/invariant_residual.py   no pass
    5. payload <- Q if S_hat < theta or r > lambda_r, else x_hat_1           router/routing_rule.py     no pass
    6. 4 - k/2 student steps from the payload (j = k/2)                      backbone/student.py        4 - k/2 passes
    7. remove the prompt frames and decode                                   backbone/vocoder.py

The draft does not depend on the teacher, so it is computed before the teacher here; that lets the page show r after
every teacher step. With k = 4 this reproduces the Tesla T4 pipeline of the feasibility pilot (13 passes).

The released system (Algorithm "Released teacher-guided sampler", 21 passes) is also here: it is the reference the
demo compares against and the fallback when calibration selects no configuration. The threshold lambda_r comes from
calibration/; until the calibration split is run the demo uses the development presets.
"""
import time

import torch

import schedule
from backbone import conditioning, loader, student, teacher, vocoder
from calibration.development_presets import DEFAULT_LAMBDA_R, describe_threshold
from router import (PROJECTED_PAYLOAD, SNR_GATE_DB, band_residuals, estimate_prompt_snr, evaluate, invariant_residual,
                    quantile_payload)


class Pipeline:
    def __init__(self, threads=None, log=print):
        t0 = time.perf_counter()
        self.torch = torch
        self.tts = loader.load(threads=threads, log=log)
        self.threads = torch.get_num_threads()
        self.load_seconds = time.perf_counter() - t0
        log(f"[pipeline] ready in {self.load_seconds:.0f} s ({self.threads} CPU threads)")

    # ------------------------------------------------------------------ backbone steps, for the analysis screens
    def prepare(self, prompt, sr, prompt_text, text, seed):
        """ctx for one utterance, with the router's input S_hat computed on the prompt as given."""
        prompt = conditioning.to_mono(prompt)
        ctx = conditioning.prepare(self.tts, prompt, sr, prompt_text, text, seed)
        ctx["prompt_snr"] = estimate_prompt_snr(prompt, sample_rate=sr)
        return ctx

    def decode(self, ctx, x):
        return vocoder.decode(self.tts, ctx, x)

    def released_system(self, ctx):
        """The released DMOSpeech 2 sampler: 8 guided steps on the 16-interval grid, endpoint at t_8, then the student
        from j = 1 (3 steps); 21 passes. Returns the final mel-spectrogram."""
        endpoint = teacher.run_path(self.tts, ctx, schedule.RELEASED_GRID, schedule.RELEASED_STEPS)
        return student.finish(self.tts, ctx, endpoint, schedule.RELEASED_TAUS)

    # ------------------------------------------------------------------ the router during generation
    def synthesize(self, prompt, sr, prompt_text, text, seed=42, k=schedule.DEFAULT_PATH, lam_r=DEFAULT_LAMBDA_R,
                   gate_db=SNR_GATE_DB, compare_reference=False, progress=None):
        """Route one prompt and text on teacher path k with threshold lam_r.

        Every input costs C(k) passes whichever payload is chosen. With compare_reference=True the same latent and
        seeds also give the teacher payload's output (when the projection was chosen) and the released system's."""
        k = schedule.check_path(k)
        emit = progress or (lambda e: None)
        t_all = time.perf_counter()
        with torch.inference_mode():
            t0 = time.perf_counter()
            ctx = self.prepare(prompt, sr, prompt_text, text, seed)
            t_prep = time.perf_counter() - t0
            emit({"phase": "prepared", "prompt_snr_db": ctx["prompt_snr"], "gate_open": ctx["prompt_snr"] >= gate_db,
                  "gate_db": float(gate_db), "lambda_r": float(lam_r), "path": k, "frames": ctx["frames"],
                  "prompt_frames": ctx["prompt_len"], "seconds": t_prep})

            t0 = time.perf_counter()
            s0 = student.draft(self.tts, ctx)
            t_draft = time.perf_counter() - t0
            emit({"phase": "draft", "tau": schedule.DRAFT_TAU, "seconds": t_draft})

            plen = ctx["prompt_len"]
            s0_gen = s0[0, plen:, :]
            r_trace, t_teacher = {}, [0.0]

            def watch(i, t_i, endpoint, seconds):       # r of every intermediate endpoint, for the display only
                r_trace[i] = invariant_residual(endpoint[0, plen:, :], s0_gen)
                t_teacher[0] += seconds
                emit({"phase": "teacher", "step": i, "t": t_i, "r": r_trace[i], "seconds": seconds, "commit": i == k})

            x_hat_1 = teacher.run_path(self.tts, ctx, schedule.ROUTER_GRID, k, on_step=watch)

            summary = evaluate(ctx["prompt_snr"], r_trace[k], lam_r=lam_r, gate_db=gate_db, k=k, r_trace=r_trace,
                               band_r=band_residuals(x_hat_1[0, plen:, :], s0_gen))
            summary["risk_certificate"] = describe_threshold(lam_r)
            payload = quantile_payload(x_hat_1, s0, plen) if summary["choice"] == PROJECTED_PAYLOAD else x_hat_1
            emit({"phase": "handover", **summary})

            t0 = time.perf_counter()
            x = student.finish(self.tts, ctx, payload, schedule.finishing_taus(k))
            t_student = time.perf_counter() - t0
            emit({"phase": "student", "seconds": t_student})

            t0 = time.perf_counter()
            audio = self.decode(ctx, x)
            t_vocoder = time.perf_counter() - t0

            result = {**summary, "seed": ctx["seed"], "frames": ctx["frames"], "prompt_frames": plen, "audio": audio,
                      "sample_rate": vocoder.SAMPLE_RATE, "audio_seconds": len(audio) / vocoder.SAMPLE_RATE,
                      "timings": {"prepare": t_prep, "draft": t_draft, "teacher": t_teacher[0],
                                  "student": t_student, "vocoder": t_vocoder}}
            if compare_reference:
                if summary["choice"] == PROJECTED_PAYLOAD:
                    t0 = time.perf_counter()
                    teacher_audio = self.decode(ctx, student.finish(self.tts, ctx, x_hat_1, schedule.finishing_taus(k)))
                    result["unstabilized"] = {"arm": "CPH8", "passes": schedule.path_cost(k)["total"] - 1,
                                              "audio": teacher_audio, "seconds": time.perf_counter() - t0}
                t0 = time.perf_counter()
                ref_audio = self.decode(ctx, self.released_system(ctx))
                result["reference"] = {"arm": "W8", "step": schedule.RELEASED_STEPS,
                                       "passes": schedule.RELEASED_PASSES, "audio": ref_audio,
                                       "seconds": time.perf_counter() - t0}
        result["timings"]["total"] = time.perf_counter() - t_all
        emit({"phase": "done", "seconds": result["timings"]["total"]})
        return result


def missing_files():
    """Checkpoints and data the demo needs that are not present."""
    import examples
    return loader.missing_checkpoints() + examples.missing_data()
