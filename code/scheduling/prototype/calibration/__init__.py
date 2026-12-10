"""The offline calibrator (Chapter 3, "Calibration with a Reliability Guarantee"). Runs once, before use, on recorded
outcomes of the calibration speakers; changes no network and adds nothing to generation. Its only outputs are the
teacher path k_hat and the residual threshold lambda_hat_r, or None (use the released system).

    failure_rule.py          Quality-failure rule F, SIM/UTMOS floors, excess-failure indicator e
    learn_then_test.py       Three-path Learn-Then-Test selection of (k_hat, lambda_hat_r) at delta/|K|
    development_presets.py   Exploratory thresholds the CPU demo uses until the calibration split is run

Standard library and NumPy only.
"""
from .development_presets import DEFAULT_LAMBDA_R, LAMBDA_R_PRESETS, calibrate_pilot_threshold, describe_threshold
from .failure_rule import excess_failure, fails, quality_floors
from .learn_then_test import (ALPHA, DELTA, LAMBDA_GRID, binomial_cdf, max_accepted_failures,
                              minimum_calibration_size, p_value, select_path_and_threshold)

__all__ = ["fails", "quality_floors", "excess_failure", "ALPHA", "DELTA", "LAMBDA_GRID", "binomial_cdf", "p_value",
           "select_path_and_threshold", "minimum_calibration_size", "max_accepted_failures", "LAMBDA_R_PRESETS",
           "DEFAULT_LAMBDA_R", "calibrate_pilot_threshold", "describe_threshold"]
