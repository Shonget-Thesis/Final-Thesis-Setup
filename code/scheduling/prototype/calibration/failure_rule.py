"""Quality-failure rule F and excess-failure indicator e (Chapter 3, Definition "Quality failure", Eqs. "SIM and UTMOS
floors" and "Excess-failure indicator"). Applied the same way to every system, the released one included.

    F(x, y) = 1  if  WER(x, y) > c  or  SIM(x, y) < s_min  or  UTMOS(y) < u_min,     c = 12.5%
    s_min, u_min = 5th percentiles of the released system's SIM and UTMOS on clean development prompts
    e(x, k, lambda) = F(x, y_{k,lambda}(x)) * (1 - F(x, y_ref(x)))

e counts a failure only when the router fails and the released system does not, so an input the router fixes cannot
offset a new failure elsewhere.
"""
import numpy as np

WER_CEILING = 0.125            # c: one misrecognized word in an eight-word sentence (WER as a fraction)
FLOOR_QUANTILE = 0.05          # floors are the 5th percentile of the released system on clean development prompts


def quality_floors(released_sim_clean_dev, released_utmos_clean_dev, q=FLOOR_QUANTILE):
    """(s_min, u_min) from the released system's scores on clean development prompts, fixed before calibration."""
    return (float(np.quantile(np.asarray(released_sim_clean_dev, dtype=np.float64), q)),
            float(np.quantile(np.asarray(released_utmos_clean_dev, dtype=np.float64), q)))


def fails(wer, sim, utmos, s_min, u_min, wer_ceiling=WER_CEILING):
    """F(x, y) for one output from its three scores."""
    return float(wer) > wer_ceiling or float(sim) < s_min or float(utmos) < u_min


def excess_failure(router_fails, released_fails):
    """e = F(router output) * (1 - F(released output)), as 0 or 1."""
    return int(bool(router_fails) and not bool(released_fails))
