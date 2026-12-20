"""Repeat the paired comparison and publish aggregate metrics only."""
import argparse
import json
import math
import platform
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SEEDS = (13, 29, 42, 71, 101)
MODELS = tuple(f"{policy}/{stage}" for policy in ("two_tower", "autoregressive")
               for stage in ("raw", "global", "grouped"))
METRICS = ("ece", "low_ece", "new_ece", "high_ece", "brier", "oracle_ece")
TITLE = "AdCalib   /   Low-exposure ECE"
FEATURE = "autoregressive/grouped"
REFERENCE = "autoregressive/raw"
PRIMARY = "low_ece"


def aggregate(reports, dataset):
    """Validate every run before taking unweighted means over independent seeds."""
    scores = {}
    for seed in SEEDS:
        report = reports[seed]
        if report.get("seed", report.get("config", {}).get("seed")) != seed:
            raise ValueError(f"seed mismatch for {seed}")
        if report.get("source", report.get("mode", report.get("data"))) != dataset:
            raise ValueError("cannot mix data sources")
        values = report["metrics"]
        selected = {}
        for model in MODELS:
            selected[model] = {}
            for metric in METRICS:
                v = values[model][metric]
                if not math.isfinite(v) or not 0 <= v <= 1:
                    raise ValueError(f"bad {metric} for {model}, seed {seed}")
                selected[model][metric] = v
        scores[str(seed)] = selected
    means = {
        name: {k: statistics.mean(s[name][k] for s in scores.values()) for k in METRICS}
        for name in MODELS
    }
    deltas = [s[FEATURE][PRIMARY] - s[REFERENCE][PRIMARY] for s in scores.values()]
    return {
        "dataset": dataset, "seeds": SEEDS, "python": platform.python_version(),
        "numpy": np.__version__, "scores": scores, "means": means,
        "paired": {"metric": PRIMARY, "treatment": FEATURE, "baseline": REFERENCE,
                   "deltas": deltas, "mean": statistics.mean(deltas),
                   "sample_sd": statistics.stdev(deltas)},
    }


def chart(summary):
    """Per-seed values show spread without implying a confidence interval."""
    scores = summary["scores"]
    color = "#007664"
    height = 175 + 48 * len(MODELS)
    high = max(x[name][PRIMARY] for x in scores.values() for name in MODELS)
    scale = min(1.0, max(0.05, math.ceil(high * 20) / 20))
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="920" height="{height}" '
        f'viewBox="0 0 920 {height}" role="img" aria-label="{TITLE}">',
        '<rect width="100%" height="100%" rx="12" fill="#f7f9fc"/>',
        '<g font-family="system-ui,sans-serif" fill="#172b43">',
        f'<text x="28" y="42" font-size="25" font-weight="700">{TITLE}</text>',
    ]
    dataset = "Synthetic"
    direction = "lower is better"
    parts.append(f'<text x="28" y="72" fill="#415771" font-size="15">'
                 f'{dataset}  /  {direction}  /  dot = run   ·   bar = mean</text>')
    for i in range(5):
        x = 270 + i * 130
        parts.append(f'<path d="M{x} 115 V{height - 32}" stroke="#dce3eb"/>')
        parts.append(f'<text x="{x}" y="104" fill="#526580" font-size="13" '
                     f'text-anchor="middle">{scale * i / 4:.2%}</text>')
    for i, name in enumerate(MODELS):
        y = 140 + 48 * i
        value = summary["means"][name][PRIMARY]
        ink = color if name == FEATURE else "#45658e"
        parts.append(f'<text x="28" y="{y + 5}" font-size="16">{name}</text>')
        parts.append(f'<rect x="270" y="{y - 8}" width="{520 * value / scale:.3f}" '
                     f'height="16" rx="3" fill="{ink}" opacity=".33"/>')
        for seed, run in scores.items():
            v = run[name][PRIMARY]
            x = 270 + 520 * v / scale
            parts.append(f'<circle cx="{x:.3f}" cy="{y}" r="4" fill="{ink}" '
                         f'stroke="white"><title>seed {seed} · {v:.3%}</title></circle>')
        parts.append(f'<text x="890" y="{y + 5}" text-anchor="end" '
                     f'font-weight="600" font-size="17">{value:.2%}</text>')
    return "\n".join(parts + ["</g></svg>"]) + "\n"


def verify(actual, reference, path="result"):
    """Fail on missing metrics, mismatched dimensions or a changed numeric result."""
    def mismatch():
        raise ValueError(f"benchmark differs at {path}")

    if isinstance(actual, dict):
        if not isinstance(reference, dict) or actual.keys() != reference.keys():
            mismatch()
        for key, item in actual.items():
            verify(item, reference[key], f"{path}/{key}")
    elif isinstance(actual, (list, tuple)):
        if not isinstance(reference, (list, tuple)) or len(actual) != len(reference):
            mismatch()
        for pos, item in enumerate(actual):
            verify(item, reference[pos], f"{path}/{pos}")
    elif isinstance(actual, (float, int)):
        if not isinstance(reference, (int, float)) or not math.isclose(
                actual, reference, rel_tol=0, abs_tol=1e-6):
            mismatch()
    elif actual != reference:
        mismatch()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HERE / "results")
    parser.add_argument("--check", action="store_true", help="compare saved scores without rewriting")
    args = parser.parse_args()
    label, dataset, extra = "synthetic", "synthetic", []
    reports = {}
    with tempfile.TemporaryDirectory() as tmp:
        for seed in SEEDS:
            dest = Path(tmp) / f"{seed}.json"
            subprocess.run([sys.executable, "-B", str(HERE / "run.py"), "--seed", str(seed),
                            "--output", str(dest), *extra], check=True, stdout=subprocess.DEVNULL)
            reports[seed] = json.loads(dest.read_text(encoding="utf-8"))
    result = aggregate(reports, dataset)
    target = args.out / f"{label}.json"
    if args.check:
        expected = json.loads(target.read_text(encoding="utf-8"))
        for name in ("dataset", "seeds", "scores", "means", "paired"):
            verify(result[name], expected[name], name)
        print(f"Verified {target}")
    else:
        args.out.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        target.with_suffix(".svg").write_text(chart(result), encoding="utf-8")
    print(json.dumps(result["paired"], indent=2))


if __name__ == "__main__":
    main()
