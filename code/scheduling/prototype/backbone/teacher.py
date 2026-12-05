"""Teacher (F5-TTS, as released): guided Euler steps on a sway grid and the endpoint estimate it hands over.

    guided velocity     v = v_c + gamma (v_c - v_u),  gamma = 2         (2 forward passes: with / without condition)
    Euler step          x_{t_{i+1}} = x_{t_i} + (t_{i+1} - t_i) v
    endpoint estimate   x_hat_1(t_i) = x_{t_i} + (1 - t_i) v(x_{t_i}, t_i)            (Eq. endpoint estimate)

A path of k steps makes k Euler steps and one endpoint evaluation: k + 1 guided evaluations, 2k + 2 passes. The
released code's stochastic term (eta) is not used, so the same input always takes the same path.
"""
import time

import torch

from schedule import CFG_STRENGTH


def guided_velocity(tts, ctx, x, t):
    """v at state x and time t, with classifier-free guidance."""
    kw = dict(x=x, cond=ctx["step_cond"], text=ctx["text_ids"], time=torch.tensor(float(t), dtype=torch.float32),
              mask=None)
    v_cond = tts.teacher(drop_audio_cond=False, drop_text=False, **kw)
    v_uncond = tts.teacher(drop_audio_cond=True, drop_text=True, **kw)
    return v_cond + (v_cond - v_uncond) * CFG_STRENGTH


def run_path(tts, ctx, grid, k, on_step=None):
    """Steps 0..k-1 on `grid` from the initial noise, then the endpoint estimate x_hat_1(t_k), which is returned.

    on_step(i, t_i, endpoint_i, seconds) is called after every guided evaluation, so a caller can watch the
    intermediate endpoint estimates at no extra pass."""
    x, endpoint = ctx["y0"].clone(), None
    for i in range(int(k) + 1):
        t0 = time.perf_counter()
        v = guided_velocity(tts, ctx, x, grid[i])
        endpoint = x + (1.0 - float(grid[i])) * v
        if on_step is not None:
            on_step(i, grid[i], endpoint, time.perf_counter() - t0)
        if i < k:
            x = x + (grid[i + 1] - grid[i]) * v
    return endpoint
