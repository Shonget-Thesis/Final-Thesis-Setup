"""The payload router: the components the method adds at inference time (Chapter 3, Table "Components of the proposed
architecture"). None of them runs a network; the student draft s_0 they read is the only added forward pass.

    prompt_snr.py            Prompt SNR estimator     S_hat from frame energies of the prompt
    quantile_projection.py   Quantile projection      payload Q(x_hat_1, s_0)
    invariant_residual.py    Residual scorer          r(x_hat_1, s_0)
    routing_rule.py          Payload router           pi_{k,lambda}: x_hat_1 or Q(x_hat_1, s_0)

NumPy only (PyTorch tensors are accepted where noted), so the rule can be tested and replayed on recorded outputs
without the model.
"""
from .invariant_residual import band_residuals, invariant_residual
from .prompt_snr import SNR_GATE_DB, estimate_prompt_snr
from .quantile_projection import quantile_payload, quantile_projection
from .routing_rule import PROJECTED_PAYLOAD, TEACHER_PAYLOAD, decide, evaluate

__all__ = ["SNR_GATE_DB", "estimate_prompt_snr", "quantile_projection", "quantile_payload", "invariant_residual",
           "band_residuals", "decide", "evaluate", "TEACHER_PAYLOAD", "PROJECTED_PAYLOAD"]
