"""Student (DMOSpeech 2, as released): the draft s_0 and the finishing steps from the payload.

Each student step at noise level tau mixes the current estimate with fresh noise and predicts again (1 pass):

    phi = (1 - tau) eps + tau x,      x <- phi + (1 - tau) g(phi, tau)

eps is drawn with a seed fixed per input and level, as in the released code, so both payloads of one input see the
same noise.

    draft      tau_0 = 0: phi is pure noise, so s_0 = eps_0 + g(eps_0, 0)               (Eq. student draft)
    finish     tau_{k/2} .. tau_3 after teacher path k (j = k/2); tau_1 .. tau_3 in the released system (j = 1)
"""
import torch

from schedule import DRAFT_TAU


def _steps(tts, ctx, x, taus):
    x = x.clone()
    for tau in taus:
        gen = torch.Generator(device="cpu")
        gen.manual_seed((int(ctx["seed"]) + int(tau * 100)) % (2 ** 31 - 1))
        eps = torch.randn(x.shape, dtype=torch.float32, generator=gen)
        tt = torch.tensor([tau], dtype=torch.float32)
        ts = tt.unsqueeze(-1).unsqueeze(-1)
        phi = (1.0 - ts) * eps + ts * x
        pred = tts.generator(x=phi, cond=ctx["cond"], text=ctx["text_ids"], time=tt,
                             drop_audio_cond=False, drop_text=False)
        x = phi + (1.0 - ts) * pred
    return x


def draft(tts, ctx):
    """s_0: one student step from pure noise (1 pass), independent of the teacher. At tau = 0 the estimate it is
    given is multiplied by zero; step_cond only supplies the shape, exactly as in the Tesla T4 runner."""
    return _steps(tts, ctx, ctx["step_cond"], [DRAFT_TAU])


def finish(tts, ctx, payload, taus):
    """The student's finishing steps from the handed-over payload (one pass per level in `taus`)."""
    return _steps(tts, ctx, payload, taus)
