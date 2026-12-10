"""Vocoder (Vocos, as released): the generated mel-spectrogram frames to a 24 kHz waveform."""

SAMPLE_RATE = 24000


def decode(tts, ctx, x):
    """Remove the prompt frames, undo the mel scaling and decode to a float waveform."""
    mel = x.permute(0, 2, 1) * tts.scale
    return tts.vocos.decode(mel[..., ctx["prompt_len"]:]).cpu().numpy().squeeze()
