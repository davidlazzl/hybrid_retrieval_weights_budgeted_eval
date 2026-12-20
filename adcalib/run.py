"""Run the paired simulator or calibrate independently observed policies."""
import argparse
import json
import os
from pathlib import Path

# Small matrix workloads run best with one worker on most CPU BLAS builds.
for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np

from calibration import evaluate
from experiment import read_logged, simulate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=Path("result.json"))
    parser.add_argument("--bootstrap", type=int, default=300, help="request bootstrap replicates")
    parser.add_argument("--logged", type=Path, help="use independent observed exposures from CSV")
    parser.add_argument("--k", type=int, help="simulator retrieval budget, default 12")
    parser.add_argument("--shift", type=float, help="simulator test-period preference shift, default 0.15")
    args = parser.parse_args()
    if args.seed < 0 or args.bootstrap < 1:
        parser.error("seed must be non-negative and bootstrap must be positive")
    try:
        if args.logged:
            if args.logged.resolve() == args.output.resolve():
                parser.error("refusing to overwrite impression CSV")
            if args.k is not None or args.shift is not None:
                parser.error("--k and --shift are simulator options")
            splits, details = read_logged(args.logged), {}
        else:
            shift = .15 if args.shift is None else args.shift
            if not np.isfinite(shift):
                parser.error("shift must be finite")
            splits, details = simulate(args.seed, k=12 if args.k is None else args.k, shift=shift)
        rng = np.random.default_rng(np.random.SeedSequence([args.seed, 867]))
        report = evaluate(splits, rng, args.bootstrap, paired=not args.logged)
        report.update({"mode": "observed" if args.logged else "synthetic",
                       "seed": args.seed, "simulation": details})
        rendered = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(f"{'Policy/calibration':30s} {'ECE':>9s} {'Brier':>9s} {'low ECE':>9s} {'low n':>8s}")
    for name, m in report["metrics"].items():
        low = f"{m['low_ece']:.5f}" if "low_ece" in m else "n/a"
        print(f"{name:30s} {m['ece']:9.5f} {m['brier']:9.5f} {low:>9s} {m['low_n']:8d}")


if __name__ == "__main__":
    main()
