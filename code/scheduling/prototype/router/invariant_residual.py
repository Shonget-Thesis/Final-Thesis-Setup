"""Invariant residual r(x_hat_1, s_0) (Chapter 3, Definition "Invariant residual"). Runs no network.

    r = ||x_hat_1 - Q(x_hat_1, s_0)||_M / (||x_hat_1||_M + eps),   eps = 1e-12

||.||_M is the Frobenius norm over the generated frames and all bands. r is zero exactly when every teacher band is a
reordering in time of the draft's band (timing alone never raises it), and its squared numerator equals
n * sum_b W_2^2 between the teacher's and the draft's per-band value distributions (Proposition "Residual as a
distance between value distributions"): it measures how far the teacher's loudness values have moved from the draft's.
"""
import numpy as np

from .quantile_projection import quantile_projection

EPS = 1e-12


def _as_float64(x):
    if hasattr(x, "detach"):                               # PyTorch tensor
        return x.detach().cpu().numpy().astype(np.float64)
    return np.asarray(x, dtype=np.float64)


def invariant_residual(teacher_gen, student_gen, eps=EPS):
    """r over (frames, bands) arrays of the generated frames."""
    t, s = _as_float64(teacher_gen), _as_float64(student_gen)
    q = quantile_projection(t, s)
    return float(np.linalg.norm(t - q) / (np.linalg.norm(t) + eps))


def band_residuals(teacher_gen, student_gen, n_bins=8, eps=EPS):
    """Display diagnostic only (not part of the routing rule): the same relative residual within n_bins groups of
    adjacent mel bands, low to high frequency, to show where the teacher's values moved."""
    t, s = _as_float64(teacher_gen), _as_float64(student_gen)
    q = quantile_projection(t, s)
    out = []
    for idx in np.array_split(np.arange(t.shape[1]), max(1, int(n_bins))):
        if len(idx):
            out.append(float(np.linalg.norm(t[:, idx] - q[:, idx]) / (np.linalg.norm(t[:, idx]) + eps)))
    return out
