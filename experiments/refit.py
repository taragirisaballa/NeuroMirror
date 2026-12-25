import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from closed_loop import (GRIDS, SEEDS, SESSION_S, VARIANTS, calibrated, closed, encoder_model, fit,  # noqa: E402
                         mean, session)

from neuromirror.kinematics import r2  # noqa: E402
from neuromirror.refit import refit  # noqa: E402

BASES = ("Kalman filter", "Wiener, 200 ms history")
SKIP = 15


def run(encoder, grids=GRIDS, **user):
    results = {"session s": SESSION_S, "seeds": list(SEEDS), "skip s": SKIP * 0.02, "grids": {}}
    for n in grids:
        half = 0.12 / n / 2
        rows = {}
        for seed in SEEDS:
            cal, held = calibrated(encoder, seed, n)
            for base in BASES:
                make = VARIANTS[base]
                original, offline = fit(make, cal, held)
                _, log = session(encoder, 400 + seed, SESSION_S, n, decoder=original.live(), **user)
                decoders = {base: original, f"{base}, retrained": refit(make, log, half, correct=False),
                            f"{base}, ReFIT": refit(make, log, half),
                            f"{base}, ReFIT skipping reaction": refit(make, log, half, skip=SKIP)}
                for name, model in decoders.items():
                    score = r2(held["intended"], model.predict(held["counts"]))
                    rows.setdefault(name, []).append({"offline R2": float(score), **closed(encoder, seed, n, model, **user)})
        results["grids"][f"{n}x{n}"] = {name: mean(r) for name, r in rows.items()}
        for name, v in results["grids"][f"{n}x{n}"].items():
            print(f"{n}x{n}  {name:38s} offline {v['offline R2']:.3f}  bits/s {v['bits per second']:.2f}  "
                  f"by seed {[round(x, 2) for x in v['bits per second by seed']]}  "
                  f"right {v['correct']:.0f} wrong {v['wrong']:.0f} timed out {v['timed out']:.0f}", flush=True)
    return results


def main():
    results = run(encoder_model())
    Path("results").mkdir(exist_ok=True)
    Path("results/refit.json").write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    sys.exit(main())
