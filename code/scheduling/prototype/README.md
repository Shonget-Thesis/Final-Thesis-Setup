# Payload router: local prototype

A local CPU demonstration of the risk-calibrated payload router of Chapter 3, running DMOSpeech 2. You give it a short voice prompt and a sentence, and it speaks the sentence in that voice with `C(k)` forward passes instead of the released system's 21. It is a demonstration, not an evaluation tool.

**What the page shows**

1. **Voice and text:** a development speaker (or your own WAV), optional damage added to the prompt (the paper's conditions, in plain words), and the text to speak.
2. **Generation steps, lit live:** student draft (1 pass) → teacher steps 0…k on the 8-interval grid → check (prompt SNR and residual) → student finish (`4 − k/2` steps) → vocoder.
3. **Output:** the speech, with passes, the saving against 21, and the time on this computer.
4. **Why this result:** the prompt SNR against the gate θ, the residual r against the path's threshold λ̂_k, and the decision in one sentence (teacher's estimate, corrected estimate, or the released system when the path has no accepted threshold).
5. **Details (folded):** side-by-side listening against the released system and the payload not chosen; the path selector (k = 2, 4, 6, giving 10, 13 or 16 passes); the calibration in use.

## Thresholds: `calibration.json`

The calibration of Chapter 3 runs offline, once, and gives one threshold per path, or none. The prototype reads it from `calibration.json` beside this file (or the file named in `PROTOTYPE_CALIBRATION`):

```json
{
  "status": "calibrated",
  "alpha": 0.05, "delta": 0.10, "n": 200,
  "source": "Chapter 4 calibration run, <date>",
  "paths": {"2": {"lambda": 0.21}, "4": {"lambda": 0.25}, "6": {"lambda": null}}
}
```

`null` means no threshold passed, so that path uses the released DMOSpeech 2 system (21 passes). The numbers above are an example of the format only. **Until the file exists**, every path uses the development threshold from the earlier development run on path k = 4 (Appendix B), and the page says "Not yet calibrated".

## Files

| File | What it is |
| --- | --- |
| `snr_invariant.py` | The router only: quantile projection `Q`, residual `r`, decision, and the candidate paths (`PATHS`, `path_passes`, `path_restart_taus`). No model and no interface |
| `calibration.py` | Reads `calibration.json`; falls back to the development threshold |
| `conditions.py` | Plain-language names of the prompt conditions (shared with the mock) |
| `snr_drift.py` | Prompt SNR estimator and grid constants |
| `engine.py` | Loads DMOSpeech 2 from `code/vendor/dmospeech2/src` (read-only) and runs the router on path k (`Engine.synthesize_path`) |
| `server.py` | Local FastAPI web server: live steps, development examples, audio |
| `mock_server.py` | Same API with placeholder audio and illustrative numbers, standard library only, for working on the page without the model |
| `web/index.html` | The page (design tokens from `presentation/index.html`) |
| `cli.py` | Terminal mode |
| `start_prototype.bat`, `start_mock.bat` | Double-click launchers |
| `SNR_INVARIANT_MATH_GUIDE.md` | Notes on the router's mathematics |

## Work on the design without the model

Double-click `start_mock.bat`, or from the repository root:

```powershell
py code\scheduling\prototype\mock_server.py
```

It opens http://127.0.0.1:8765 with six made-up speakers, placeholder tones instead of speech, and illustrative SNR and residual values chosen so that every decision can be seen (clean keeps the teacher's estimate; hiss, rumble, echo and phone line trigger the residual; heavy hiss trips the gate). Nothing it shows is a result. Edit `web/index.html`, save, and refresh: the real server serves the same file. To preview a calibrated state or a fallback path, point `PROTOTYPE_CALIBRATION` at a test file.

## Run the real prototype

Needs `.venv`, `ckpts/model_85000.pt`, `ckpts/model_1500.pt` and `research/data/seed-tts-eval/en` (all git-ignored). Once, from the repository root:

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install torch==2.5.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cpu
.venv\Scripts\python -m pip install -r code\scheduling\prototype\requirements.txt
.venv\Scripts\python code\scheduling\download_ckpts.py
.venv\Scripts\python -c "from huggingface_hub import snapshot_download; snapshot_download(repo_id='zhaochenyang20/seed-tts-eval', repo_type='dataset', local_dir='research/data/seed-tts-eval', allow_patterns=['en/*'])"
```

Then double-click `start_prototype.bat`, or run `.venv\Scripts\python code\scheduling\prototype\server.py`.

**Terminal mode:**

```powershell
.venv\Scripts\python code\scheduling\prototype\cli.py --example 38 --condition gauss25 --path 4 --compare
.venv\Scripts\python code\scheduling\prototype\cli.py --prompt my_voice.wav --prompt-text "What the prompt says." --text "What to say." --out out.wav
```

## Notes

- **CPU only.** Times reflect this computer; pass counts are exact (`C(k) = 2(k+1) + 1 + (4 − k/2)`).
- **Development speakers only** in the examples, never calibration or test speakers.
- **Conditions:** seven of the paper's eight; background babble needs the DEMAND recordings and is not offered.
- **Not adviser-reviewed.**
