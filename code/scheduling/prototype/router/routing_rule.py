"""Payload routing rule pi_{k,lambda} (Chapter 3, Definition "Payload routing rule"). Runs no network.

    pi_{k,lambda}(x) = Q(x_hat_1, s_0)   if S_hat < theta  or  r(x_hat_1, s_0) > lambda
                       x_hat_1           otherwise

The router passes the corrected payload when the prompt is clearly noisy or when the teacher's loudness values have
moved too far from the draft's, and trusts the teacher otherwise. The path k fixes the cost; the rule only chooses
*what* crosses, so both payloads cost the same C(k) passes (Proposition "Fixed cost and no added network"). Raising
lambda can only send more inputs to the teacher payload (Proposition "Monotone routing").

The two payload labels are the ones the experiment records and the web page use.
"""
from schedule import (CANDIDATE_PATHS, DEFAULT_PATH, PAPER_PASSES, RELEASED_PASSES, commit_time, finishing_taus,
                      path_cost)

from .prompt_snr import SNR_GATE_DB

TEACHER_PAYLOAD = "CPH8"        # x_hat_1 handed over unchanged ("commit-point handover" on the 8-interval grid)
PROJECTED_PAYLOAD = "CPQH"      # Q(x_hat_1, s_0) handed over ("commit-point quantile handover")


def decide(prompt_snr, residual, lam_r, gate_db=SNR_GATE_DB):
    """The payload pi_{k,lambda} selects: PROJECTED_PAYLOAD if S_hat < theta or r > lambda, else TEACHER_PAYLOAD."""
    project = float(prompt_snr) < float(gate_db) or float(residual) > float(lam_r)
    return PROJECTED_PAYLOAD if project else TEACHER_PAYLOAD


def trigger(prompt_snr, residual, lam_r, gate_db=SNR_GATE_DB):
    """Which test fired ("snr", "residual", "both" or "none") and a one-line reason for the display."""
    snr_low, r_high = prompt_snr < gate_db, residual > lam_r
    if snr_low and r_high:
        return "both", (f"SNR {prompt_snr:.1f} dB < {gate_db:.0f} dB and r = {residual:.3f} > lambda_r = {lam_r:.3f}: "
                        "switch to condition-safe CPQH")
    if snr_low:
        return "snr", (f"SNR {prompt_snr:.1f} dB < {gate_db:.0f} dB (gate closed, r = {residual:.3f}): "
                       "switch to condition-safe CPQH")
    if r_high:
        return "residual", (f"SNR {prompt_snr:.1f} dB >= {gate_db:.0f} dB passed the SNR gate, "
                            f"but r = {residual:.3f} > lambda_r = {lam_r:.3f} caught non-monotone residual: "
                            "switch to CPQH")
    return "none", (f"SNR {prompt_snr:.1f} dB >= {gate_db:.0f} dB and r = {residual:.3f} <= lambda_r = {lam_r:.3f}: "
                    "safe to hand over teacher endpoint (CPH8)")


def evaluate(prompt_snr, residual, lam_r, gate_db=SNR_GATE_DB, k=DEFAULT_PATH, r_trace=None, band_r=None):
    """The routing decision with its reason and the cost of path k, as reported by the pipeline and the web page."""
    prompt_snr, residual, lam_r, gate_db = float(prompt_snr), float(residual), float(lam_r), float(gate_db)
    choice = decide(prompt_snr, residual, lam_r, gate_db)
    fired, reason = trigger(prompt_snr, residual, lam_r, gate_db)
    passes = path_cost(k)
    return {
        "method": "SNR_R",
        "path": int(k),
        "candidate_paths": list(CANDIDATE_PATHS),
        "prompt_snr_db": prompt_snr,
        "gate_db": gate_db,
        "gate_open": prompt_snr >= gate_db,
        "residual_r": residual,
        "lambda_r": lam_r,
        "r_trace": {str(i): float(v) for i, v in sorted((r_trace or {}).items())},
        "band_residuals": [float(v) for v in (band_r or [])],
        "choice": choice,
        "flagged": choice == PROJECTED_PAYLOAD,
        "trigger": fired,
        "reason": reason,
        "handover_step": int(k),
        "handover_time": commit_time(k),
        "student_taus": list(finishing_taus(k)),
        "passes": passes["total"],
        "teacher_passes": passes["teacher"],
        "draft_passes": passes["draft"],
        "student_passes": passes["student"],
        "reference_passes": RELEASED_PASSES,
        "paper_passes": PAPER_PASSES,
        "saving": 1.0 - passes["total"] / RELEASED_PASSES,
        "saving_vs_paper": 1.0 - passes["total"] / PAPER_PASSES,
    }
