"""Development thresholds for the CPU demo: exploratory, NOT the calibrated (k_hat, lambda_hat) of Chapter 3.

The confirmatory calibration (learn_then_test.py, Chapter 3's Algorithm) needs the 200-speaker calibration split,
which has not been run. Until then the demo uses thresholds fixed during the exploratory feasibility pilot
(Appendix E) on the four-step path k = 4, from Tesla T4 records of development speakers 31-60
(research/experiments/EXP-034-invariant-residual/results/quality.csv):

    ltt_15     0.3416   pilot test below, alpha = 0.15, delta = 0.10 (p = 0.048); default
    ltt_10     0.3816   pilot test below, alpha = 0.10, delta = 0.10 (p = 0.042)
    empirical  0.3400   chosen on the pilot's calibration half with at most 15% of clean prompts projected
    snr_only   10.00    residual effectively disabled: the 20 dB SNR gate alone (ablation)

The pilot's test (calibrate_pilot_threshold) differs from Chapter 3's in its risk: it bounds unnecessary
projections of *clean* prompts (projected although the projection does not raise UTMOS by more than 0.30), tests
thresholds from "never project" downwards on one path, and uses n = 30 clean development prompts. Chapter 3 bounds
excess quality failures against the released system over all conditions, tests three paths at delta/3, and uses the
calibration split. These presets are therefore reported as development evidence only.
"""
from .learn_then_test import binomial_cdf

SNR_GATE_DB = 20.0
EMPIRICAL_DEV_LAMBDA_R = 0.34004843191300677
LTT_15_LAMBDA_R = 0.34161274793996665
LTT_10_LAMBDA_R = 0.3816179751252351

LAMBDA_R_PRESETS = {
    "ltt_15": {
        "value": LTT_15_LAMBDA_R,
        "alpha": 0.15,
        "delta": 0.10,
        "p_value": 0.04802889862602791,
        "short": "0.342 · LTT (15%)",
        "label": "0.342 — Development preset: pilot LTT on EXP-034 dev (alpha=0.15, delta=0.10, p=0.048; "
                 "EXP-035 unseen: 10.0% clean flags, 90/90 spectral)",
    },
    "ltt_10": {
        "value": LTT_10_LAMBDA_R,
        "alpha": 0.10,
        "delta": 0.10,
        "p_value": 0.042391158275216195,
        "short": "0.382 · LTT (10%)",
        "label": "0.382 — Development preset: strict pilot LTT on EXP-034 dev (alpha=0.10, delta=0.10, p=0.042; "
                 "EXP-035 unseen: 3.3% clean flags, 89/90 spectral)",
    },
    "empirical": {
        "value": EMPIRICAL_DEV_LAMBDA_R,
        "short": "0.340 · Dev Emp",
        "label": "0.340 — EXP-033 empirical constraint (<=15% clean flags without finite-sample LTT correction)",
    },
    "snr_only": {
        "value": 10.0,
        "short": "Off · SNR only",
        "label": "10.00 — Ablation (r disabled): acts as 20 dB SNR-only gate (misses high-SNR spectral noise)",
    },
}
DEFAULT_PRESET = "ltt_15"
DEFAULT_LAMBDA_R = LAMBDA_R_PRESETS[DEFAULT_PRESET]["value"]


def calibrate_pilot_threshold(rows, alpha=0.15, delta=0.10, gate_db=SNR_GATE_DB, needed_margin=0.30):
    """The feasibility pilot's fixed-sequence test that produced the ltt_15 / ltt_10 presets (not Chapter 3's).

    rows: EXP-034 quality.csv rows (condition, prompt_snr, r, utmos_CPH8, utmos_CPQH). Thresholds are tested from
    lambda = inf (never project on r) down through the observed r values; lambda is accepted while
    BinomCDF(k_wrong; n_clean, alpha) <= delta, where k_wrong counts clean prompts projected although the projection
    does not raise UTMOS by more than needed_margin. Returns the last accepted threshold or None.
    """
    clean = [row for row in rows if row.get("condition") == "clean"]
    n_clean = len(clean)
    if n_clean == 0:
        raise ValueError("Cannot run the pilot calibration without clean prompt rows.")

    def needed(row):
        return (float(row["utmos_CPQH"]) - float(row["utmos_CPH8"])) > float(needed_margin)

    certified = None
    for lam in [float("inf")] + sorted({float(row["r"]) for row in rows}, reverse=True):
        def flagged(row, lam=lam):
            return float(row["prompt_snr"]) < float(gate_db) or float(row["r"]) > lam

        k_err = sum(1 for row in clean if flagged(row) and not needed(row))
        p_val = binomial_cdf(k_err, n_clean, float(alpha))
        if p_val > float(delta):
            break
        mean_u = sum(float(row["utmos_CPQH" if flagged(row) else "utmos_CPH8"]) for row in rows) / len(rows)
        certified = {"lambda_r": float(lam), "alpha": float(alpha), "delta": float(delta), "k_err": int(k_err),
                     "n_clean": int(n_clean), "cal_wrong_rate": float(k_err / n_clean), "p_value": float(p_val),
                     "cal_mean_utmos": float(mean_u)}
    return certified


def describe_threshold(lam_r, tol=1e-6):
    """What a threshold is, for the display: a development preset, or a custom uncalibrated value."""
    val = float(lam_r)
    for preset in LAMBDA_R_PRESETS.values():
        if abs(val - float(preset["value"])) <= tol:
            if "alpha" in preset:
                return (f"Development preset (pilot LTT): clean false-flag risk <= {preset['alpha']:.0%} "
                        f"at {1.0 - preset['delta']:.0%} confidence on EXP-034 dev (p={preset['p_value']:.3f}); "
                        "not the Chapter 3 calibrated threshold")
            return preset["label"]
    return f"Custom lambda_r = {val:.3f} (uncalibrated threshold)"
