"""Quantile projection Q(x_hat_1, s_0) (Chapter 3, Definition "Quantile projection"). Runs no network.

    Q(x_hat_1, s_0)[t, b] = s_0,b,(rank_b(t))

In every mel band b, the draft's sorted values are placed at the teacher's time ranks: the frame where the teacher is
loudest receives the draft's largest value, and so on (ties broken by frame order). The teacher supplies *when*
(timing, intonation); the student draft supplies *which* loudness values. Any strictly increasing per-band change of
the teacher's estimate (copied steady noise, channel gain) leaves Q unchanged (Proposition "Invariance and
maximality of the projection").

Arrays are (frames, bands) for one utterance's generated frames, or (1, frames, bands) for a whole payload.
NumPy arrays and PyTorch tensors are both accepted; the result has the input's type.
"""
import numpy as np


def quantile_projection(teacher_gen, student_gen):
    """Q(x_hat_1, s_0) over the generated frames: the draft's per-band sorted values at the teacher's time ranks."""
    if hasattr(student_gen, "clone"):                      # PyTorch tensors
        import torch

        order = torch.sort(teacher_gen, dim=0, stable=True).indices     # frames from quietest to loudest, per band
        values = torch.sort(student_gen, dim=0, stable=True).values     # s_0,b,(1) <= ... <= s_0,b,(n)
        ranks = torch.argsort(order, dim=0)                              # rank_b(t)
        return torch.gather(values, 0, ranks)
    s = np.asarray(student_gen, dtype=np.float64)
    order = np.argsort(np.asarray(teacher_gen, dtype=np.float64), axis=0, kind="stable")
    out = np.empty_like(s)
    np.put_along_axis(out, order, np.sort(s, axis=0, kind="stable"), axis=0)
    return out


def quantile_payload(teacher_endpoint, student_draft, prompt_len):
    """The projected payload over (1, frames, bands): the draft's prompt frames [:prompt_len], then
    Q(x_hat_1, s_0) on the generated frames."""
    out = student_draft.clone() if hasattr(student_draft, "clone") else np.array(student_draft, copy=True)
    out[0, prompt_len:, :] = quantile_projection(teacher_endpoint[0, prompt_len:, :], student_draft[0, prompt_len:, :])
    return out
