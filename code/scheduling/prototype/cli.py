"""Terminal mode of the payload-router prototype: prints steps live and saves the output WAV.

    .venv\\Scripts\\python code\\scheduling\\prototype\\cli.py --example 38 --condition gauss25 --path 4 --compare
    .venv\\Scripts\\python code\\scheduling\\prototype\\cli.py --prompt my_voice.wav --prompt-text "What the prompt says." \\
        --text "What the voice should say." --out out.wav

The threshold for the chosen path comes from calibration.json (calibration.py); --lambda overrides it.
"""
import argparse
import sys
from pathlib import Path

import calibration as calib
import engine as eng
import snr_invariant as si


def main(argv=None):
    p = argparse.ArgumentParser(description="Payload-router prototype (terminal)")
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--example", help="development example: 1-based number (1-100) or utterance ID")
    src.add_argument("--prompt", help="your own prompt WAV/FLAC")
    p.add_argument("--condition", default="clean", choices=eng.OFFLINE_CONDITIONS,
                   help="degradation applied to an example prompt (matching EXP-034)")
    p.add_argument("--prompt-text", default="", help="the prompt's transcript (needed with --prompt)")
    p.add_argument("--text", default="", help="text to speak (default for an example: its target sentence)")
    p.add_argument("--path", type=int, default=si.DEFAULT_PATH, choices=si.PATHS,
                   help="candidate teacher path k (teacher steps 0..k on the 8-interval grid)")
    p.add_argument("--lambda", dest="lam", type=float, default=None,
                   help="residual threshold (default: the calibrated threshold of the path)")
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--compare", action="store_true",
                   help="also synthesize the other payload and the released system (21 passes)")
    p.add_argument("--threads", type=int, default=None)
    p.add_argument("--out", default="router_output.wav")
    a = p.parse_args(argv)

    if a.example:
        items = eng.development_examples()
        it = (items[int(a.example) - 1] if a.example.isdigit()
              else next((x for x in items if x["utt_id"] == a.example), None))
        if it is None:
            sys.exit(f"Unknown example {a.example!r}")
        prompt, sr = eng.load_example(it, a.condition)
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
            gate = "passed" if e["gate_open"] else "below"
            lam = "none (released system)" if e["lambda"] is None else f"{e['lambda']:.3f}"
            print(f"  path k = {e['path']['k']} ({e['path']['passes']} passes); prompt SNR {e['prompt_snr_db']:.1f} dB "
                  f"({gate} the {e['gate_db']:.0f} dB gate); threshold {lam}; {e['frames']} frames to generate")
        elif e["phase"] == "draft":
            print(f"  draft s0 (1 pass): {e['seconds']:5.1f} s")
        elif e["phase"] == "teacher":
            mark = f"  <- commit (t = {e['t']:.4f})" if e["commit"] else ""
            print(f"  teacher step {e['step']}  t = {e['t']:.4f}  r = {e['r']:6.3f}  {e['seconds']:5.1f} s{mark}")
        elif e["phase"] == "student":
            print(f"  student finish: {e['seconds']:.1f} s")
        elif e["phase"] == "fallback":
            print(f"  released system (no accepted threshold): {e['seconds']:.1f} s")

    cal = calib.load()
    lam = calib.threshold(cal, a.path) if a.lam is None else a.lam
    engine = eng.Engine(threads=a.threads)
    res = engine.synthesize_path(prompt, sr, prompt_text, text, seed=seed, path=a.path, lam=lam,
                                 compare=a.compare, progress=show)
    out = Path(a.out)
    out.write_bytes(eng.wav_bytes(res["audio"]))
    if res["fallback"]:
        print("\nDecision: released system (the calibration accepted no threshold for this path)")
    else:
        print(f"\nDecision: {res['payload']} payload (trigger: {res['trigger']}; r = {res['residual_r']:.3f}, "
              f"threshold {res['lambda']:.3f}, {cal['status']})")
    print(f"Cost: {res['passes']} of {si.W8_REFERENCE_PASSES} passes. Time {res['timings']['total']:.1f} s "
          f"for {res['audio_seconds']:.1f} s of speech. Saved {out}")
    for key, suffix in (("other", "_other_payload"), ("reference", "_released")):
        branch = res.get(key)
        if branch and "audio" in branch:
            path = out.with_name(out.stem + suffix + out.suffix)
            path.write_bytes(eng.wav_bytes(branch["audio"]))
            print(f"{key.capitalize()} saved {path}")


if __name__ == "__main__":
    main()
