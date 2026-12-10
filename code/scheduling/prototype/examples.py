"""Demo inputs: development-split speakers only (never calibration or test) with the experiments' per-utterance
seeds, the experiments' prompt degradations, and WAV encoding for playback. Not part of the method.

Seed-TTS English examples are read from research/data/seed-tts-eval/en (override with SEED_TTS_EN_DIR). The
degradations are those of the Tesla T4 runs (code/colab/run_invariant_residual.py); babble needs the DEMAND corpus
and is not offered.
"""
import io
import os
import sys
from pathlib import Path

import numpy as np

from backbone.vocoder import SAMPLE_RATE

ROOT = Path(__file__).resolve().parents[3]
COLAB_DIR = ROOT / "code/colab"
DATA_DIR = Path(os.environ.get("SEED_TTS_EN_DIR", ROOT / "research/data/seed-tts-eval/en"))
OFFLINE_CONDITIONS = ("clean", "gauss25", "pink25", "hp25", "noisy15", "reverb03", "reverb09", "telephone")

if str(COLAB_DIR) not in sys.path:
    sys.path.insert(0, str(COLAB_DIR))


def missing_data():
    return [] if (DATA_DIR / "meta.lst").exists() else ["research/data/seed-tts-eval/en"]


def development_examples():
    """The 100 development speakers with their experiment seeds."""
    import run_followup_tests as rf
    return rf.split_items("development")


def degrade_prompt(prompt, sr, condition, seed):
    """The experiments' prompt degradation (identical arithmetic, including pink25 and hp25)."""
    import run_invariant_residual as ir
    if condition not in OFFLINE_CONDITIONS:
        raise ValueError(f"Unknown or unavailable condition {condition!r}; choose one of {OFFLINE_CONDITIONS}")
    return ir.degrade(np.asarray(prompt, dtype=np.float32), sr, condition, seed)   # dtype as in the T4 runs


def load_example(item, condition="clean"):
    """An example's prompt as the experiments see it under `condition`: (waveform, sample rate)."""
    import soundfile as sf
    audio, sr = sf.read(str(DATA_DIR / item["prompt_wav_rel"]), dtype="float32", always_2d=False)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    return degrade_prompt(audio, sr, condition, item["input_seed"]), sr


def wav_bytes(audio, sr=SAMPLE_RATE, peak=0.99):
    """16-bit WAV for listening. The pipeline normalizes the prompt to RMS 0.3, so generated speech can exceed full
    scale; it is scaled down only if it would clip. Playback only: the experiments score the unscaled float audio."""
    import soundfile as sf
    x = np.asarray(audio, dtype=np.float32)
    top = float(np.max(np.abs(x))) if x.size else 0.0
    if top > peak:
        x = x * (peak / top)
    buf = io.BytesIO()
    sf.write(buf, x, sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()
