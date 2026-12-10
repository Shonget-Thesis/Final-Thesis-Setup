"""Duration predictor (as released): the number of frames to generate for the target text."""
import tempfile
from pathlib import Path

import soundfile as sf
import torch

MIN_FRAMES = 10


def predict_frames(tts, prompt, sr, text, prompt_text, seed):
    """Generated-frame count, from the prompt as given (before volume normalization), seeded per input."""
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "prompt.wav"
        sf.write(str(path), prompt, sr)
        torch.manual_seed(seed)
        return max(MIN_FRAMES, int(tts.predict_duration(str(path), text, prompt_text, dp_softmax_range=0.7,
                                                        temperature=0)))
