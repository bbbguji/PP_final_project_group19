"""Reader for the KBH1 output format written by every program (see docs/EVALUATION.md)."""
import sys

import numpy as np


def load(path):
    """Return dict with W, H, status, brightness and (if present) steps, evals,
    steps_far, steps_mid, h_rel.  Arrays have shape (H, W); row 0 = first image row."""
    with open(path, "rb") as f:
        if f.read(4) != b"KBH1":
            sys.exit(f"{path}: not a KBH1 file")
        W, H, ver = (int(v) for v in np.frombuffer(f.read(12), dtype="<i4"))
        n = W * H
        d = {"W": W, "H": H, "version": ver, "path": path}
        d["status"] = np.frombuffer(f.read(n), dtype="i1").reshape(H, W)
        d["brightness"] = np.frombuffer(f.read(8 * n), dtype="<f8").reshape(H, W)
        if ver >= 2:
            for name in ("steps", "evals", "steps_far", "steps_mid"):
                d[name] = np.frombuffer(f.read(4 * n), dtype="<i4").reshape(H, W)
            d["h_rel"] = np.frombuffer(f.read(8 * n), dtype="<f8").reshape(H, W)
    return d
