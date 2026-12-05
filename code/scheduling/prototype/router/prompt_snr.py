"""Prompt SNR estimate S_hat (Chapter 3, Definition "Prompt SNR estimate"). Router input; runs no network.

    S_hat = clip_[0, 50]( 10 log10( E_top / E_bottom ) )

The prompt waveform is cut into 25 ms frames every 10 ms. E_top is the mean energy of the loudest half of the frames
(speech), E_bottom the mean energy of the quietest 10% (background). Computed on the prompt as given, before its
volume is normalized; 0 dB when the prompt has fewer than two frames.

Same arithmetic as estimate_prompt_snr in code/scheduling/sampler.py (checked by code/tests/test_prototype_router.py).
"""
import numpy as np

SNR_GATE_DB = 20.0          # theta: fixed, not calibrated; prompts below it receive the projection


def estimate_prompt_snr(waveform, sample_rate=24000, eps=1e-8):
    """S_hat in dB for a mono waveform."""
    x = np.asarray(waveform)
    if x.ndim > 1:
        x = x.squeeze()
    frame_length = round(0.025 * sample_rate)
    hop_length = round(0.010 * sample_rate)
    num_frames = 1 + (len(x) - frame_length) // hop_length
    if num_frames < 2:
        return 0.0
    frames = np.lib.stride_tricks.as_strided(
        x, shape=(num_frames, frame_length), strides=(x.strides[0] * hop_length, x.strides[0]))
    energy = np.sort(np.mean(frames ** 2, axis=-1))
    e_bottom = np.mean(energy[:max(1, round(0.10 * len(energy)))])     # quietest 10%: background
    e_top = np.mean(energy[len(energy) // 2:])                         # loudest half: speech
    return float(np.clip(10.0 * np.log10((e_top + eps) / (e_bottom + eps)), 0.0, 50.0))
