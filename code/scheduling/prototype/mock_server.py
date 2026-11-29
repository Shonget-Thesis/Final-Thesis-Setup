"""Mock server for designing the prototype page without the model (Python standard library only).

    py code\\scheduling\\prototype\\mock_server.py          (then open http://127.0.0.1:8765)

It serves web/index.html and answers the same API as server.py, with made-up examples, placeholder tones instead of
speech, and illustrative SNR and residual values chosen per condition so that every routing outcome can be seen. No
number it shows is a result. Edit web/index.html, save, and refresh the browser; the real server serves the same file.
"""
import argparse
import io
import json
import math
import os
import random
import struct
import sys
import threading
import time
import uuid
import wave
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import conditions as cond  # noqa: E402
WEB = HERE / "web"
CALIBRATION_FILE = Path(os.environ.get("PROTOTYPE_CALIBRATION", HERE / "calibration.json"))
SR = 24000
PATHS = (2, 4, 6)
DEFAULT_PATH = 4
GATE_DB = 20.0
REFERENCE_PASSES = 21
DEVELOPMENT_LAMBDA = 0.34161274793996665          # as calibration.DEVELOPMENT_LAMBDA
TEACHER_GRID = [1.0 - math.cos(math.pi * i / 16.0) for i in range(9)]
STUDENT_SCHEDULE = [1.0 - math.cos(math.pi * j / 8.0) for j in range(4)]

# Illustrative prompt SNR (dB) and residual per condition, so each routing outcome appears. Not measured values.
MOCK_SIGNALS = {"clean": (34.0, 0.18), "gauss25": (27.0, 0.62), "pink25": (28.0, 0.55), "hp25": (29.0, 0.58),
                "noisy15": (15.0, 0.71), "reverb03": (31.0, 0.24), "reverb09": (30.0, 0.44),
                "telephone": (38.0, 0.39)}
EXAMPLES = [
    {"utt_id": "mock-01", "speaker_id": "Speaker 1", "prompt_text": "I usually take the early train into the city.",
     "gt_text": "The meeting has been moved to Thursday afternoon.", "input_seed": 101},
    {"utt_id": "mock-02", "speaker_id": "Speaker 2", "prompt_text": "We planted tomatoes along the back fence.",
     "gt_text": "Please remember to water the garden before you leave.", "input_seed": 102},
    {"utt_id": "mock-03", "speaker_id": "Speaker 3", "prompt_text": "The library closes an hour earlier on Sundays.",
     "gt_text": "Your books are due back at the end of the month.", "input_seed": 103},
    {"utt_id": "mock-04", "speaker_id": "Speaker 4", "prompt_text": "She painted the kitchen a pale shade of green.",
     "gt_text": "Turn left at the second light and park near the gate.", "input_seed": 104},
    {"utt_id": "mock-05", "speaker_id": "Speaker 5", "prompt_text": "Our team finally won the regional final.",
     "gt_text": "Tickets for the next game go on sale tomorrow morning.", "input_seed": 105},
    {"utt_id": "mock-06", "speaker_id": "Speaker 6", "prompt_text": "The soup needs a little more salt and pepper.",
     "gt_text": "Dinner will be ready in about twenty minutes.", "input_seed": 106},
]
JOBS = {}


def path_info(k):
    restart = STUDENT_SCHEDULE[k // 2:]
    passes = 2 * (k + 1) + 1 + (4 - k // 2)
    return {"k": k, "commit_time": TEACHER_GRID[k], "teacher_steps": k + 1, "teacher_passes": 2 * (k + 1),
            "draft_passes": 1, "student_passes": len(restart), "restart_taus": restart, "passes": passes,
            "reference_passes": REFERENCE_PASSES, "saving": 1.0 - passes / REFERENCE_PASSES}


def load_calibration():
    if not CALIBRATION_FILE.exists():
        return {"status": "development", "alpha": None, "delta": None, "n": None,
                "source": "Development threshold from the path k = 4 development run (Appendix B); not calibrated",
                "paths": {str(k): {"lambda": DEVELOPMENT_LAMBDA} for k in PATHS}}
    data = json.loads(CALIBRATION_FILE.read_text(encoding="utf-8"))
    paths = {}
    for k in PATHS:
        e = (data.get("paths") or {}).get(str(k))
        lam = e.get("lambda") if isinstance(e, dict) else e
        paths[str(k)] = {"lambda": None if lam is None else float(lam)}
    return {"status": data.get("status", "calibrated"), "alpha": data.get("alpha"), "delta": data.get("delta"),
            "n": data.get("n"), "source": data.get("source", CALIBRATION_FILE.name), "paths": paths}


def tone(seconds, seed, noise=0.0, f0=140.0, dull=False):
    """A voice-like placeholder: a gliding harmonic tone in syllable-sized bursts (not speech)."""
    rng = random.Random(seed)
    n = int(seconds * SR)
    syll = [rng.uniform(0.16, 0.28) for _ in range(int(seconds / 0.16) + 2)]
    edges, t = [], 0.0
    for d in syll:
        edges.append((t, t + d * 0.8))
        t += d
    out = bytearray()
    phase, si = 0.0, 0
    for i in range(n):
        ts = i / SR
        while si < len(edges) - 1 and ts > edges[si][1] + 0.04:
            si += 1
        a, b = edges[si]
        env = math.sin(math.pi * min(1.0, max(0.0, (ts - a) / (b - a)))) if a <= ts <= b else 0.0
        f = f0 * (1 + 0.12 * math.sin(2 * math.pi * 0.7 * ts + seed) + 0.04 * math.sin(2 * math.pi * 5 * ts))
        phase += 2 * math.pi * f / SR
        h = math.sin(phase) + 0.5 * math.sin(2 * phase) + (0.0 if dull else 0.25 * math.sin(3 * phase))
        x = 0.28 * env * h + noise * rng.uniform(-1, 1)
        out += struct.pack("<h", int(max(-1.0, min(1.0, x)) * 32000))
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(bytes(out))
    return buf.getvalue()


NOISE = {"clean": 0.0, "gauss25": 0.02, "pink25": 0.02, "hp25": 0.015, "noisy15": 0.07, "reverb03": 0.005,
         "reverb09": 0.01, "telephone": 0.01}


def run_job(job_id, args):
    job = JOBS[job_id]
    ev = job["events"]
    k, lam, condition, seed = args["path"], args["lam"], args["condition"], args["seed"]
    info = path_info(k)
    rng = random.Random(seed * 31 + k)
    snr, r_end = MOCK_SIGNALS.get(condition, (30.0, 0.3))
    snr += rng.uniform(-1.5, 1.5)
    r_end = max(0.02, r_end + rng.uniform(-0.04, 0.04))
    words = max(4, len(args["text"].split()))
    secs = 0.32 * words + 0.4
    job["status"] = "running"
    timings = {}

    def step(name, seconds, **e):
        time.sleep(seconds)
        timings[name] = timings.get(name, 0.0) + seconds
        ev.append({"phase": name, "seconds": seconds, **e})

    step("prepared", 0.5, prompt_snr_db=snr, gate_db=GATE_DB, gate_open=snr >= GATE_DB, lambda_=lam, path=info,
         frames=int(secs * 93.75))
    ev[-1]["lambda"] = ev[-1].pop("lambda_")
    if lam is None:
        step("fallback", 2.4)
        result = {"fallback": True, "payload": "released", "passes": REFERENCE_PASSES, "path": info,
                  "prompt_snr_db": snr, "gate_db": GATE_DB, "lambda": None}
        job["audio"] = {"output": tone(secs, seed, 0.0)}
    else:
        step("draft", 0.3, tau=0.0)
        r_trace = {}
        for i in range(k + 1):
            r_i = r_end * (0.55 + 0.45 * (i + 1) / (k + 1)) + rng.uniform(-0.015, 0.015)
            r_i = r_end if i == k else max(0.01, r_i)
            r_trace[str(i)] = r_i
            step("teacher", 0.35, step=i, t=TEACHER_GRID[i], r=r_i, commit=i == k, k=k)
        trigger = ("both" if snr < GATE_DB and r_end > lam else "snr" if snr < GATE_DB
                   else "residual" if r_end > lam else "none")
        payload = "teacher" if trigger == "none" else "projected"
        ev.append({"phase": "handover", "payload": payload, "trigger": trigger, "residual_r": r_end,
                   "prompt_snr_db": snr, "lambda": lam})
        step("student", 0.18 * info["student_passes"])
        step("vocoder", 0.3)
        result = {"fallback": False, "payload": payload, "trigger": trigger, "residual_r": r_end, "r_trace": r_trace,
                  "prompt_snr_db": snr, "gate_db": GATE_DB, "lambda": lam, "passes": info["passes"], "path": info}
        job["audio"] = {"output": tone(secs, seed, 0.0)}
        if args["compare"]:
            time.sleep(0.8)
            other = "teacher" if payload == "projected" else "projected"
            bad = other == "teacher" and trigger != "none"
            result["other"] = {"payload": other, "seconds": 0.5}
            result["reference"] = {"passes": REFERENCE_PASSES, "seconds": 2.4}
            job["audio"]["other"] = tone(secs, seed, NOISE.get(condition, 0.0) * 1.5 if bad else 0.0, dull=bad)
            job["audio"]["reference"] = tone(secs, seed + 7, NOISE.get(condition, 0.0) if condition != "noisy15" else 0.0)
    job["audio"]["prompt"] = tone(4.0, seed + 1, NOISE.get(condition, 0.0), f0=150.0)
    total = sum(timings.values())
    result.update({"seed": seed, "frames": int(secs * 93.75), "sample_rate": SR, "audio_seconds": secs,
                   "timings": {**timings, "total": total}})
    ev.append({"phase": "done", "seconds": total})
    job["result"] = result
    job["status"] = "done"


def parse_form(handler):
    ctype = handler.headers.get("Content-Type", "")
    body = handler.rfile.read(int(handler.headers.get("Content-Length", 0) or 0))
    fields = {}
    if "multipart/form-data" in ctype:
        boundary = ctype.split("boundary=")[1].strip().strip('"').encode()
        for part in body.split(b"--" + boundary):
            if b"\r\n\r\n" not in part:
                continue
            head, _, val = part.partition(b"\r\n\r\n")
            name = None
            for token in head.decode("utf-8", "replace").split(";"):
                token = token.strip()
                if token.startswith("name="):
                    name = token[5:].strip('"')
            if name:
                fields[name] = val[:-2] if val.endswith(b"\r\n") else val
        return {k: (v.decode("utf-8", "replace") if k != "file" else v) for k, v in fields.items()}
    return {k: v[0] for k, v in parse_qs(body.decode()).items()}


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def send(self, code, body, ctype="application/json", headers=None):
        if not isinstance(body, (bytes, bytearray)):
            body = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        for k, v in (headers or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        u = urlparse(self.path)
        q = {k: v[0] for k, v in parse_qs(u.query).items()}
        p = u.path
        if p == "/":
            return self.send(200, (WEB / "index.html").read_bytes(), "text/html; charset=utf-8")
        if p == "/api/status":
            return self.send(200, {"mode": "mock", "ready": True, "loading": False, "error": None, "threads": None,
                                   "load_seconds": 0, "missing": [], "examples": len(EXAMPLES),
                                   "conditions": cond.CONDITIONS[:], "gate_db": GATE_DB,
                                   "paths": [path_info(k) for k in PATHS], "default_path": DEFAULT_PATH,
                                   "reference_passes": REFERENCE_PASSES, "calibration": load_calibration()})
        if p == "/api/examples":
            return self.send(200, EXAMPLES)
        if p == "/api/example_audio":
            ex = next((e for e in EXAMPLES if e["utt_id"] == q.get("utt_id")), None)
            if ex is None:
                return self.send(404, {"detail": "unknown example"})
            c = q.get("condition", "clean")
            return self.send(200, tone(4.0, ex["input_seed"] + 1, NOISE.get(c, 0.0), f0=150.0), "audio/wav")
        if p.startswith("/api/jobs/"):
            parts = p.split("/")
            j = JOBS.get(parts[3])
            if j is None:
                return self.send(404, {"detail": "unknown job"})
            if len(parts) == 4:
                since = int(q.get("since", 0))
                return self.send(200, {"status": j["status"], "label": j["label"], "inputs": j["inputs"],
                                       "events": j["events"][since:], "n_events": len(j["events"]),
                                       "result": j.get("result"), "error": j.get("error"),
                                       "audio": sorted(j.get("audio", {}))})
            if parts[4] == "audio" and len(parts) == 6 and parts[5] in j.get("audio", {}):
                return self.send(200, j["audio"][parts[5]], "audio/wav")
            if parts[4] == "download" and "output" in j.get("audio", {}):
                return self.send(200, j["audio"]["output"], "audio/wav",
                                 {"Content-Disposition": f'attachment; filename="router_{parts[3]}.wav"'})
        return self.send(404, {"detail": "not found"})

    def do_POST(self):
        if urlparse(self.path).path != "/api/jobs":
            return self.send(404, {"detail": "not found"})
        f = parse_form(self)
        text = (f.get("text") or "").strip()
        if not text:
            return self.send(400, {"detail": "Type the text to speak."})
        k = int(f.get("path") or DEFAULT_PATH)
        if k not in PATHS:
            return self.send(400, {"detail": f"path must be one of {PATHS}"})
        source = f.get("source", "example")
        if source == "example":
            ex = next((e for e in EXAMPLES if e["utt_id"] == f.get("utt_id")), None)
            if ex is None:
                return self.send(404, {"detail": "unknown example"})
            seed, condition, label = ex["input_seed"], f.get("condition", "clean"), ex["speaker_id"]
        else:
            if not f.get("file"):
                return self.send(400, {"detail": "Upload a WAV prompt."})
            if not (f.get("prompt_text") or "").strip():
                return self.send(400, {"detail": "Type what the prompt says (its transcript)."})
            seed, condition, label = 42, "clean", "uploaded prompt"
        s = int(f.get("seed") or -1)
        seed = seed if s < 0 else s
        lam = load_calibration()["paths"][str(k)]["lambda"]
        job_id = uuid.uuid4().hex[:12]
        JOBS[job_id] = {"status": "queued", "events": [], "label": label,
                        "inputs": {"text": text, "path": k, "lambda": lam, "seed": seed, "source": source,
                                   "condition": condition if source == "example" else None}}
        args = {"path": k, "lam": lam, "condition": condition, "seed": seed, "text": text,
                "compare": str(f.get("compare", "")).lower() in ("1", "true", "on", "yes")}
        threading.Thread(target=run_job, args=(job_id, args), daemon=True).start()
        return self.send(200, {"job": job_id})


def main():
    p = argparse.ArgumentParser(description="Mock server for the prototype page (no model)")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--no-browser", action="store_true")
    a = p.parse_args()
    url = f"http://{a.host}:{a.port}"
    print(f"[mock] {url}  (placeholder audio and illustrative numbers; edit web/index.html and refresh)")
    if not a.no_browser:
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    ThreadingHTTPServer((a.host, a.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
