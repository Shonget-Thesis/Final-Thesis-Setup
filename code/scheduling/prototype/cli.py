"""Terminal mode of the payload-router prototype (SNR_R): prints every step live and saves the output WAV.

    .venv\\Scripts\\python code\\scheduling\\prototype\\cli.py --example 45 --condition gauss25 --compare
    .venv\\Scripts\\python code\\scheduling\\prototype\\cli.py --example 45 --condition gauss25 --path 6
    .venv\\Scripts\\python code\\scheduling\\prototype\\cli.py --prompt my_voice.wav \\
        --prompt-text "What the prompt says." --text "What the voice should say." --out out.wav
"""
import argparse
import sys
from pathlib import Path

import examples as ex
import pipeline as pl
import schedule
from calibration.development_presets import DEFAULT_PRESET, LAMBDA_R_PRESETS


def main(argv=None):
    p = argparse.ArgumentParser(description="Payload-router prototype, SNR + Invariant Residual (terminal)")
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--example", help="development example: 1-based number (1-100) or utterance ID")
    src.add_argument("--prompt", help="your own prompt WAV/FLAC")
    p.add_argument("--condition", default="clean", choices=ex.OFFLINE_CONDITIONS,
                   help="degradation applied to an example prompt (matching EXP-034)")
    p.add_argument("--prompt-text", default="", help="the prompt's transcript (needed with --prompt)")
    p.add_argument("--text", default="", help="text to speak (default for an example: its target sentence)")
    p.add_argument("--path", type=int, default=schedule.DEFAULT_PATH, choices=schedule.CANDIDATE_PATHS,
                   help="teacher path k (steps on the 8-interval grid): 2, 4 or 6 = 10, 13 or 16 passes (default 4; "
                        "the development presets were fixed on k = 4)")
    p.add_argument("--preset", default=DEFAULT_PRESET, choices=tuple(LAMBDA_R_PRESETS),
                   help="development threshold preset (default: ltt_15; overridden by --lambda-r)")
    p.add_argument("--lambda-r", "--lambda", dest="lam_r", type=float, default=None,
                   help="explicit invariant residual threshold (overrides --preset)")
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--compare", action="store_true",
                   help="also synthesize the teacher payload (when the projection was chosen) and the 21-pass "
                        "released system")
    p.add_argument("--threads", type=int, default=None)
    p.add_argument("--out", default="snr_invariant_output.wav")
    a = p.parse_args(argv)

    if a.example:
        items = ex.development_examples()
        it = (items[int(a.example) - 1] if a.example.isdigit()
              else next((x for x in items if x["utt_id"] == a.example), None))
        if it is None:
            sys.exit(f"Unknown example {a.example!r}")
        prompt, sr = ex.load_example(it, a.condition)
        prompt_text, text = a.prompt_text or it["prompt_text"], a.text or it["gt_text"]
        seed = it["input_seed"] if a.seed is None else a.seed
        print(f"Example {it['utt_id']} ({a.condition})")
    else:
        import soundfile as sf
        prompt, sr = sf.read(a.prompt, dtype="float32", always_2d=False)
        if not a.prompt_text or not a.text:
            sys.exit("--prompt needs --prompt-text and --text")
        prompt_text, text, seed = a.prompt_text, a.text, 42 if a.seed is None else a.seed

    def show(e):
        if e["phase"] == "prepared":
            gate = "open" if e["gate_open"] else "CLOSED"
            print(f"  prompt SNR {e['prompt_snr_db']:.1f} dB (gate {e['gate_db']:.0f} dB: {gate}); "
                  f"lambda_r = {e['lambda_r']:.3f}; {e['frames']} frames to generate")
        elif e["phase"] == "draft":
            print(f"  draft s0 (tau={e['tau']:.1f}, 1 pass): {e['seconds']:5.1f} s")
        elif e["phase"] == "teacher":
            mark = f"  <- commit (t={e['t']:.4f})" if e["commit"] else ""
            print(f"  teacher step {e['step']}  t = {e['t']:.4f}  r = {e['r']:6.3f}  {e['seconds']:5.1f} s{mark}")
        elif e["phase"] == "student":
            print(f"  student completion ({len(schedule.finishing_taus(a.path))} steps): {e['seconds']:.1f} s")

    lam_r = LAMBDA_R_PRESETS[a.preset]["value"] if a.lam_r is None else a.lam_r
    router = pl.Pipeline(threads=a.threads)
    res = router.synthesize(prompt, sr, prompt_text, text, seed=seed, k=a.path, lam_r=lam_r,
                            compare_reference=a.compare, progress=show)
    out = Path(a.out)
    out.write_bytes(ex.wav_bytes(res["audio"]))
    print(f"\nDecision: {res['choice']} (r = {res['residual_r']:.3f}; {res['reason']})")
    print(f"Threshold: {res['risk_certificate']}")
    print(f"Cost (path k={res['path']}): {res['passes']} of {res['reference_passes']} released-system passes "
          f"({res['saving']:.0%} saved; {res['saving_vs_paper']:.0%} vs the 30-pass paper configuration). "
          f"Time {res['timings']['total']:.1f} s "
          f"for {res['audio_seconds']:.1f} s of speech. Saved {out}")
    unstab = res.get("unstabilized")
    if unstab and "audio" in unstab:
        up = out.with_name(out.stem + "_unstabilized_cph8" + out.suffix)
        up.write_bytes(ex.wav_bytes(unstab["audio"]))
        print(f"Teacher payload, not projected ({unstab['passes']} passes) saved {up}")
    ref = res.get("reference")
    if ref and "audio" in ref:
        rp = out.with_name(out.stem + "_reference_w8" + out.suffix)
        rp.write_bytes(ex.wav_bytes(ref["audio"]))
        print(f"Released system ({ref['passes']} passes) saved {rp}")


if __name__ == "__main__":
    main()
