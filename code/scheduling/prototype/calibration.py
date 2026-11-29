"""Per-path router thresholds for the prototype (Chapter 3, Section on calibration).

The calibration of Chapter 3 runs once, offline, and returns one threshold lambda_k for each candidate teacher path,
or none when no threshold passes the test (that path then uses the released DMOSpeech 2 system). The prototype only
reads its result from `calibration.json` beside this file (or the path in PROTOTYPE_CALIBRATION):

    {
      "status": "calibrated",
      "alpha": 0.05, "delta": 0.10, "n": 200,
      "source": "Chapter 4 calibration run, <date>",
      "paths": {"2": {"lambda": 0.21}, "4": {"lambda": 0.25}, "6": {"lambda": null}}
    }

Until that file exists, every path uses the development threshold from the earlier development run on path k = 4
(Appendix B), and the page says that the threshold is not calibrated.
"""
import json
import os
from pathlib import Path

import snr_invariant as si

HERE = Path(__file__).resolve().parent
CALIBRATION_FILE = Path(os.environ.get("PROTOTYPE_CALIBRATION", HERE / "calibration.json"))
DEVELOPMENT_LAMBDA = si.DEFAULT_LAMBDA_R


def development():
    return {
        "status": "development",
        "alpha": None, "delta": None, "n": None,
        "source": "Development threshold from the path k = 4 development run (Appendix B); not calibrated",
        "paths": {str(k): {"lambda": DEVELOPMENT_LAMBDA} for k in si.PATHS},
    }


def load(path=None):
    """The calibration in use: the file's contents if it exists and is valid, else the development threshold."""
    path = Path(path or CALIBRATION_FILE)
    if not path.exists():
        return development()
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    paths = data.get("paths") or {}
    out = {
        "status": data.get("status", "calibrated"),
        "alpha": data.get("alpha"), "delta": data.get("delta"), "n": data.get("n"),
        "source": data.get("source", str(path.name)),
        "paths": {},
    }
    for k in si.PATHS:
        entry = paths.get(str(k))
        if entry is None:
            out["paths"][str(k)] = {"lambda": None}
            continue
        lam = entry.get("lambda") if isinstance(entry, dict) else entry
        out["paths"][str(k)] = {"lambda": None if lam is None else float(lam)}
    return out


def threshold(cal, k):
    """lambda_k, or None when the calibration accepted no threshold (the path falls back to the released system)."""
    return cal["paths"].get(str(int(k)), {}).get("lambda")
