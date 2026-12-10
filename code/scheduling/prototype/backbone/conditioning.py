"""Inputs of the networks for one utterance, prepared as the released code and the experiments do it.

The prompt is normalized to RMS 0.3 and resampled; the prompt text and target text become one token sequence; the
duration predictor fixes the total length; the mask M marks the frames to generate; and the initial noise x_{t_0}
is drawn with the input's seed. The result `ctx` is what the teacher, the student and the vocoder read.
"""
import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence

from . import duration_predictor

TARGET_RMS = 0.3
MEL_BANDS = 100


def to_mono(prompt):
    prompt = np.asarray(prompt)
    if prompt.ndim > 1:
        prompt = prompt.mean(axis=0) if prompt.shape[0] < prompt.shape[-1] else prompt.mean(axis=1)
    return np.ascontiguousarray(prompt)


def ensure_sentence_end(ref_text):
    """The prompt-text rule of f5_tts.infer.utils_infer.preprocess_ref_audio_text (its audio processing is discarded by
    the thesis pipeline, so only this part is repeated)."""
    if not ref_text.endswith(". ") and not ref_text.endswith("。"):
        ref_text += " " if ref_text.endswith(".") else ". "
    return ref_text


def prepare(tts, prompt, sr, prompt_text, text, seed):
    """ctx for one utterance: conditioning, text ids, mask, prompt length and initial noise y0 = x_{t_0}."""
    from f5_tts.infer.utils_infer import convert_char_to_pinyin

    ref_text = ensure_sentence_end(prompt_text.strip())
    audio = torch.from_numpy(prompt).float().unsqueeze(0)
    rms = torch.sqrt(torch.mean(torch.square(audio)))
    if rms < TARGET_RMS:
        audio = audio * TARGET_RMS / rms
    if sr != tts.target_sample_rate:
        import torchaudio
        audio = torchaudio.transforms.Resample(sr, tts.target_sample_rate)(audio)
    frames = duration_predictor.predict_frames(tts, prompt, sr, text, prompt_text, seed)
    text_list = convert_char_to_pinyin([ref_text + text])
    cond, text_ids, step_cond, cond_mask, _, dur_tensor = tts._prepare_inputs(
        audio, text_list, audio.shape[-1] // tts.hop_length + frames)
    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed))
    y0 = pad_sequence([torch.randn(d, MEL_BANDS, dtype=torch.float32, generator=gen) for d in dur_tensor],
                      padding_value=0, batch_first=True)
    prompt_len = int(cond_mask.sum().item())
    return {"cond": cond, "text_ids": text_ids, "step_cond": step_cond, "prompt_len": prompt_len, "y0": y0,
            "seed": int(seed), "frames": int(y0.shape[1] - prompt_len)}   # generated frames, as the CSVs report them
