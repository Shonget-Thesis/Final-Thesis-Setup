"""Learn-Then-Test selection of the teacher path and the residual threshold (Chapter 3, Algorithm "Learn-Then-Test
selection of the teacher path and the residual threshold", Eqs. "Empirical risk", "Binomial p-value" and "Minimum
calibration size with zero failures"). Runs once, offline, on recorded outcomes; adds nothing to generation.

For each candidate path k in K = {2, 4, 6}, the thresholds lambda_1 < ... < lambda_G (from "project everything" to
"project least") are tested in that fixed order. Threshold g is accepted when

    p_{k,g} = P( Bin(n, alpha) <= n * R_hat_{k,g} ) <= delta / |K|,     R_hat_{k,g} = (1/n) sum_l e(x_l, k, lambda_g),

and the test of the path stops at the first threshold that is not accepted. The least costly path with an accepted
threshold is selected with its last accepted threshold; if no path has one, nothing is selected and the released
system is used. Then P( R(k_hat, lambda_hat) <= alpha ) >= 1 - delta (Proposition "Risk control").

A calibration record is one input (one speaker) with the outcomes of Algorithm "Recording the outcomes of one input":

    {"prompt_snr": S_hat, "r": {k: r_k}, "fails_teacher": {k: F(teacher payload)},
     "fails_projection": {k: F(projection)}, "fails_released": F(released system)}

Standard library only. The same selection is simulated in code/analysis/ltt_sim.py (Appendix B), and
code/tests/test_prototype_calibration.py checks that both select the same configuration.
"""
import math

from schedule import CANDIDATE_PATHS, path_cost

from .failure_rule import excess_failure

ALPHA = 0.05                   # tolerated excess-failure risk
DELTA = 0.10                   # allowed probability that calibration selects an unsafe configuration
THETA_DB = 20.0                # fixed prompt SNR gate, not calibrated
LAMBDA_GRID = tuple(round(0.05 * g, 2) for g in range(21))    # Lambda = {0.00, 0.05, ..., 1.00}, G = 21


def binomial_cdf(k, n, p):
    """P(X <= k) for X ~ Binomial(n, p), exactly."""
    if k < 0:
        return 0.0
    if k >= n:
        return 1.0
    if p <= 0.0:
        return 1.0
    if p >= 1.0:
        return 0.0
    q = 1.0 - p
    return float(sum(math.comb(n, i) * (p ** i) * (q ** (n - i)) for i in range(int(k) + 1)))


def p_value(excess_failures, n, alpha=ALPHA):
    """p_{k,g}: the chance of seeing so few excess failures if the true risk were exactly alpha."""
    return binomial_cdf(int(excess_failures), int(n), float(alpha))


def router_fails(record, k, lam, theta_db=THETA_DB):
    """F of the router's output on path k with threshold lam, read from the record: the rule picks which payload's
    recorded outcome applies, so no speech is generated again."""
    project = float(record["prompt_snr"]) < theta_db or float(record["r"][k]) > lam
    return bool(record["fails_projection"][k] if project else record["fails_teacher"][k])


def count_excess_failures(records, k, lam, theta_db=THETA_DB):
    """n * R_hat_{k,g}: inputs on which the router fails and the released system does not."""
    return sum(excess_failure(router_fails(rec, k, lam, theta_db), rec["fails_released"]) for rec in records)


def fixed_sequence_test(records, k, grid=LAMBDA_GRID, alpha=ALPHA, level=DELTA / len(CANDIDATE_PATHS),
                        theta_db=THETA_DB):
    """Fixed-sequence test of one path. Returns (lambda_hat^(k) or None, the rows of the test)."""
    n, accepted, rows = len(records), None, []
    for lam in grid:
        failures = count_excess_failures(records, k, lam, theta_db)
        p = p_value(failures, n, alpha)
        rows.append({"lambda": lam, "excess_failures": failures, "p_value": p, "accepted": p <= level})
        if p > level:
            break
        accepted = lam
    return accepted, rows


def select_path_and_threshold(records, paths=CANDIDATE_PATHS, grid=LAMBDA_GRID, alpha=ALPHA, delta=DELTA,
                              theta_db=THETA_DB):
    """The calibrated configuration: {"path": k_hat, "lambda_r": lambda_hat, ...}, or None (use the released system)."""
    if not records:
        raise ValueError("Calibration needs at least one recorded input.")
    level = delta / len(paths)                       # delta shared equally among the paths (union bound)
    per_path = {}
    for k in paths:
        lam, rows = fixed_sequence_test(records, k, grid, alpha, level, theta_db)
        per_path[k] = {"lambda_r": lam, "tests": rows}
    accepted = sorted((path_cost(k)["total"], k) for k in paths if per_path[k]["lambda_r"] is not None)
    if not accepted:
        return None
    k_hat = accepted[0][1]                            # least costly accepted path
    return {"path": k_hat, "lambda_r": per_path[k_hat]["lambda_r"], "passes": path_cost(k_hat)["total"],
            "alpha": alpha, "delta": delta, "level_per_path": level, "n": len(records), "per_path": per_path}


def minimum_calibration_size(alpha=ALPHA, delta=DELTA, n_paths=len(CANDIDATE_PATHS)):
    """Smallest n at which a threshold with zero excess failures can be accepted: (1 - alpha)^n <= delta / |K|."""
    return math.ceil(math.log(delta / n_paths) / math.log(1.0 - alpha))


def max_accepted_failures(n, alpha=ALPHA, level=DELTA / len(CANDIDATE_PATHS)):
    """Largest number of excess failures among n inputs that still lets a threshold be accepted (-1 if none)."""
    k = -1
    while k + 1 <= n and p_value(k + 1, n, alpha) <= level:
        k += 1
    return k
