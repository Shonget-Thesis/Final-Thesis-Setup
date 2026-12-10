"""Load the released DMOSpeech 2 networks on CPU, weights frozen.

The vendored source (code/vendor/dmospeech2/src) is imported read-only. Checkpoints come from ckpts/ (override with
DMO_CKPT_DIR) and are the published files:
    model_85000.pt   teacher + student (generator)
    model_1500.pt    duration predictor
"""
import gc
import os
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[4]
VENDOR_SRC = ROOT / "code/vendor/dmospeech2/src"
CKPT_DIR = Path(os.environ.get("DMO_CKPT_DIR", ROOT / "ckpts"))
VOCAB_FILE = VENDOR_SRC / "f5_tts/infer/examples/vocab.txt"     # the 2545-entry Emilia ZH-EN pinyin vocabulary
CHECKPOINTS = {"model_85000.pt": "e143188f7c46b69abb60786937d79b89dac9777d3c4c1e91a97634bcd39ebf2c",
               "model_1500.pt": "6bd50428f3b5f0f25c1a60a0053f40ee47c817bda03c8ee120100f22680ae4c2"}
TRAINING_ONLY = ("fake_unet", "cls_pred_branch", "ctc_model", "sv_model_en", "sv_model_zh")

if str(VENDOR_SRC) not in sys.path:
    sys.path.insert(0, str(VENDOR_SRC))


def missing_checkpoints():
    return [f"ckpts/{name}" for name in CHECKPOINTS if not (CKPT_DIR / name).exists()]


def _load_vocabulary():
    with open(VOCAB_FILE, "r", encoding="utf-8") as f:
        vocab = {line[:-1]: i for i, line in enumerate(f)}
    assert vocab[" "] == 0 and len(vocab) == 2545, "unexpected vocabulary"
    return vocab, len(vocab)


def _use_bundled_vocabulary():
    """The vendored snapshot lacks data/Emilia_ZH_EN_pinyin/vocab.txt, which DMOInference and the guidance model load
    by dataset name. The same 2545-entry vocabulary ships in f5_tts/infer/examples/vocab.txt; the loader is redirected
    to it in memory, so no vendored file changes."""
    import f5_tts.model.utils as f5u
    import infer as dmo_infer
    if getattr(f5u.get_tokenizer, "_bundled", False):
        return
    original = f5u.get_tokenizer

    def get_tokenizer(dataset_name, tokenizer="pinyin"):
        if dataset_name == "Emilia_ZH_EN" and tokenizer == "pinyin":
            return _load_vocabulary()
        return original(dataset_name, tokenizer)

    get_tokenizer._bundled = True
    f5u.get_tokenizer = get_tokenizer          # guidance_model imports it from here when the model is built
    dmo_infer.get_tokenizer = get_tokenizer    # infer.py bound the name at import


def load(threads=None, log=print):
    """The released DMOInference object: .teacher (F5-TTS), .generator (student), .predict_duration, .vocos."""
    missing = missing_checkpoints()
    if missing:
        raise FileNotFoundError(f"Missing checkpoints in {CKPT_DIR}: {missing}")
    torch.set_num_threads(int(threads or max(1, (os.cpu_count() or 2) - 1)))
    _use_bundled_vocabulary()
    from infer import DMOInference

    log("[backbone] loading DMOSpeech 2 (teacher, student, duration predictor, vocoder) on CPU ...")
    tts = DMOInference(student_checkpoint_path=str(CKPT_DIR / "model_85000.pt"),
                       duration_predictor_path=str(CKPT_DIR / "model_1500.pt"), device=torch.device("cpu"))
    guidance = tts.model.guidance_model
    for name in TRAINING_ONLY:                 # inference uses real_unet (the teacher) and the generator only
        if hasattr(guidance, name):
            delattr(guidance, name)
    gc.collect()
    return tts
