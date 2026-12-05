# Payload-router prototype (CPU demonstration)

An inference-time implementation of the Chapter 3 architecture on the released DMOSpeech 2 networks, with no
retraining. The code is organized like the architecture figure and the components table of Chapter 3: one folder per
group (frozen backbone, router, offline calibrator), one file per component, and one file (`pipeline.py`) that joins
them in the order of the chapter's generation algorithm. It runs on CPU with development speakers only. It is a
demonstration, not an evaluation tool, and it has not been reviewed by the adviser.

## Architecture → code

```
prompt audio, prompt text, target text
 ├─► router/prompt_snr.py            S_hat                                      no pass
 └─► backbone/conditioning.py        inputs, duration (duration_predictor.py), initial noise
      ├─► backbone/teacher.py        k guided Euler steps, x_hat_1 at t_k       2k + 2 passes
      └─► backbone/student.py        draft(): s_0 from noise                    1 pass
           ▼
      router/quantile_projection.py  Q(x_hat_1, s_0)                            no pass
      router/invariant_residual.py   r(x_hat_1, s_0)                            no pass
      router/routing_rule.py         Q if S_hat < 20 dB or r > lambda_r,        no pass
                                     else x_hat_1        ◄── k_hat, lambda_hat_r from calibration/ (offline, once)
           ▼
      backbone/student.py            finish(): 4 - k/2 steps from the payload   4 - k/2 passes
      backbone/vocoder.py            mel-spectrogram to waveform
```

| Group | Component (Chapter 3 components table) | File | Chapter 3 | Passes |
| --- | --- | --- | --- | --- |
| Frozen backbone | Duration predictor | [backbone/duration_predictor.py](backbone/duration_predictor.py) | Baseline sampler | as released |
| | Teacher (F5-TTS) | [backbone/teacher.py](backbone/teacher.py) | Eqs. teacher time grid, endpoint estimate | 2k + 2 |
| | Student draft | [backbone/student.py](backbone/student.py) `draft` | Eq. student draft | 1 |
| | Student finish | [backbone/student.py](backbone/student.py) `finish` | restart at j = k/2 | 4 − k/2 |
| | Vocoder (Vocos) | [backbone/vocoder.py](backbone/vocoder.py) | Baseline sampler | as released |
| Router (added, inference) | Prompt SNR estimator | [router/prompt_snr.py](router/prompt_snr.py) | Def. prompt SNR estimate | 0 |
| | Quantile projection | [router/quantile_projection.py](router/quantile_projection.py) | Def. quantile projection; Prop. invariance and maximality | 0 |
| | Residual scorer | [router/invariant_residual.py](router/invariant_residual.py) | Def. invariant residual; Props. zero residual, Wasserstein distance | 0 |
| | Payload router π<sub>k,λ</sub> | [router/routing_rule.py](router/routing_rule.py) | Def. payload routing rule; Props. fixed cost, monotone routing | 0 |
| Calibrator (added, offline) | Quality-failure rule | [calibration/failure_rule.py](calibration/failure_rule.py) | Def. quality failure; Eqs. floors, excess failure | — |
| | Learn-Then-Test selection | [calibration/learn_then_test.py](calibration/learn_then_test.py) | Algorithm LTT selection; Prop. risk control; Eq. minimum calibration size | run once |
| Shared | Grids, candidate paths, cost | [schedule.py](schedule.py) | Eqs. teacher time grid, candidate paths; Prop. cost identity | — |
| Assembly | Router during generation; released system | [pipeline.py](pipeline.py) | Algorithms router during generation, released sampler | C(k) = 10, 13, 16; 21 |

Cost per utterance: C(k) = (2k + 2) + 1 + (4 − k/2) = 10, 13 or 16 passes for k = 2, 4, 6, whichever payload is
chosen; the released system costs 21 and the paper configuration 30.

**Dependency rule.** `router/` and `calibration/` use only NumPy and the standard library and never import the
model, so they are tested and replayed on recorded outputs without PyTorch. `backbone/` wraps the released networks
and never imports the router. Only `pipeline.py` joins the two. [MATH_GUIDE.md](MATH_GUIDE.md) maps every function to
its formula.

## Other files

| File | What it is |
| --- | --- |
| [calibration/development_presets.py](calibration/development_presets.py) | The thresholds the demo uses until the calibration split is run (below), and the feasibility pilot's test that produced them |
| [examples.py](examples.py) | Demo inputs: development speakers with their experiment seeds, the experiments' prompt degradations, WAV encoding |
| [server.py](server.py), [web/index.html](web/index.html) | Local web page with live step streaming (FastAPI) |
| [cli.py](cli.py) | Terminal mode |
| [start_prototype.bat](start_prototype.bat) | Double-click launcher (CRLF preserved) |
| [requirements.txt](requirements.txt) | Tested package versions |

## What the demo runs, and what is still to come

- **Teacher path.** The four-step path (k = 4, t<sub>4</sub> = 0.2929, 13 passes) by default, the path of the
  feasibility pilot. `cli.py --path 2` or `--path 6` runs the other candidate paths.
- **Threshold.** A development preset, not the calibrated (k̂, λ̂<sub>r</sub>). Chapter 3's calibrator is
  implemented in `calibration/learn_then_test.py` and tested against the chapter's numbers and against the
  Appendix B simulation; it will select the path and threshold from the calibration split's recorded outcomes
  after the proposal.
- **Labels on the page.** The page keeps the experiment records' labels: `CPH8` = teacher payload x̂<sub>1</sub>,
  `CPQH` = projection Q(x̂<sub>1</sub>, s<sub>0</sub>), `W8` = released system (21 passes), `P25` = paper
  configuration (30 passes).

## Run it

**Option 1:** double-click `code\scheduling\prototype\start_prototype.bat`.

**Option 2:** from the repository root:

```powershell
.venv\Scripts\python code\scheduling\prototype\server.py
```

The page opens at http://127.0.0.1:8765.

**Terminal mode:**

```powershell
.venv\Scripts\python code\scheduling\prototype\cli.py --example 45 --condition gauss25 --compare
.venv\Scripts\python code\scheduling\prototype\cli.py --example 45 --condition gauss25 --path 6
.venv\Scripts\python code\scheduling\prototype\cli.py --prompt my_voice.wav --prompt-text "What the prompt says." --text "What to say." --out out.wav
```

## Suggested demo (recorded development examples)

Development examples `#31–#60` carry recorded Colab T4 `EXP-034` metrics in the page. Example `#45`
(`common_voice_en_203357-common_voice_en_203358`, `339` frames) shows both tests of the routing rule:

| Condition | Recorded `SNR` / `r` | Choice (`lambda_r = 0.342`) | `EXP-034` T4 UTMOS (teacher payload → projection) |
| --- | --- | --- | --- |
| `clean` | `>= 20 dB`, `r = 0.253 <= 0.342` | **teacher payload** (keeps full prosody) | `3.85` (stays teacher payload) |
| `gauss25` | `>= 20 dB`, `r = 0.727 > 0.342` | **projection** (caught by `r`) | `1.25 -> 4.20` |
| `pink25` | `>= 20 dB`, `r > 0.342` | **projection** (caught by `r`) | `1.86 -> 3.76` |
| `hp25` | `>= 20 dB`, `r > 0.342` | **projection** (caught by `r`) | `1.25 -> 4.07` |
| `noisy15` | `< 20 dB` (gate closed) | **projection** (caught by the SNR gate) | Stabilized |

Switching the preset chip to **`Off · SNR only`** (`lambda_r = 10.00`) disables the residual test, so `gauss25`,
`pink25` and `hp25` fall through to the teacher payload, reproducing the `EXP-034` failure mode side by side.

## Development presets

These thresholds were fixed in the exploratory feasibility pilot (Appendix E) on the four-step path, with a test that
bounds unnecessary projections of clean prompts on `n = 30` clean development prompts. That is a different risk and
a different split from Chapter 3's calibration, which bounds excess quality failures against the released system
over all conditions on the calibration split, so they are development evidence only.

| Preset (`--preset`) | $\lambda_r$ | Pilot test (`EXP-034`, `n = 30` clean) | Held-out (`EXP-035`, `30` unseen) |
| --- | --- | --- | --- |
| `ltt_15` *(default)* | `0.3416` | $\alpha = 0.15, \delta = 0.10$: `1/30` (`p = 0.048`) | `3/30` (`10.0%`) clean flags, **`90/90`** spectral caught, `2.8885` UTMOS |
| `ltt_10` *(strict)* | `0.3816` | $\alpha = 0.10, \delta = 0.10$: `0/30` (`p = 0.042`) | `1/30` (`3.3%`) clean flags, `89/90` (`98.9%`) spectral caught, `2.8850` UTMOS |
| `empirical` | `0.3400` | `EXP-033` empirical `<= 15%` rule | `3/30` (`10.0%`) clean flags, `90/90` spectral caught, `2.8885` UTMOS |
| `snr_only` | `10.00` | Residual disabled (`< 20 dB` gate only) | `0/90` spectral caught, `2.2014` UTMOS |

## Inputs

- **Seed-TTS examples:** `100` development speakers only (never calibration or test), with experiment seeds.
- **Conditions offered:** `clean`, `gauss25`, `pink25`, `hp25`, `noisy15`, `reverb03`, `reverb09`, `telephone`
  (`babble15` needs DEMAND and is excluded).
- **Upload WAV/FLAC:** 3–12 s voice prompt plus its transcript.

## Setup (checkpoints & environment)

Uses `.venv`, `ckpts/model_85000.pt`, `ckpts/model_1500.pt`, and `research/data/seed-tts-eval/en` (see
[requirements.txt](requirements.txt)). `.venv/`, `ckpts/`, and `research/data/` are git-ignored.

## Tests

`python -m unittest discover -s code/tests -p "test_prototype_*.py"` runs the router, calibrator and pipeline tests
(the backbone and server tests need `.venv`, which has PyTorch and FastAPI):

| Test file | Checks |
| --- | --- |
| [test_prototype_router.py](../../tests/test_prototype_router.py) | SNR estimate, Q, r and the routing rule against the T4 runner code and Chapter 3's propositions |
| [test_prototype_calibration.py](../../tests/test_prototype_calibration.py) | Failure rule and floors, Learn-Then-Test against Chapter 3's numbers and the Appendix B simulation, development presets |
| [test_prototype_pipeline.py](../../tests/test_prototype_pipeline.py) | Grids and costs, forward-pass counts of every path, six-step run vs. shorter paths, draft, released system, server, page |

## Notes

- **CPU only.** Wall-clock times reflect local CPU execution; forward-pass counts (`13` vs `21` released / `30`
  paper configuration) match the T4 runs.
- **Development demonstration.** Not adviser-reviewed.
