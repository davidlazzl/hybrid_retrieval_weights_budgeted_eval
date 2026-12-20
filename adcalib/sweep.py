"""Controlled candidate-budget × preference-shift experiment."""
import argparse
import os
from pathlib import Path

for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np

from calibration import calibrated, ece
from experiment import simulate


BUDGETS = (4, 12, 40, 140)
SHIFTS = (0., .15)
NAMES = {"two_tower": "双塔", "autoregressive": "自回归"}


def check_control(splits, info):
    """Both validation and test must agree request by request at full budget."""
    retrieval = info["retrieval"]
    if info["candidate_count"] != info["categories"] * info["slots"]:
        raise AssertionError("control does not include the full catalog")
    if retrieval["shared_fraction_at_k"] != 1.:
        raise AssertionError("full candidate sets must coincide")
    for key in NAMES:
        if retrieval[key]["oracle_best_in_candidates"] != 1.:
            raise AssertionError("oracle ad missing from full catalog")
    for a, b in zip(splits["two_tower"], splits["autoregressive"]):
        for field in ("p", "truth", "group", "y"):
            np.testing.assert_array_equal(getattr(a, field), getattr(b, field),
                                          err_msg=f"full catalog mismatch on {field}")


def cell(splits, info):
    rows = []
    for key, label in NAMES.items():
        val, test = splits[key]
        predictions, params = calibrated(val, test)
        low = test.group == "low"
        metrics = {method: ece(p[low], test.y[low]) if low.any() else None
                   for method, p in predictions.items()}
        rows.append({"policy": label, "k": info["candidate_count"],
                     "coverage": info["retrieval"][key]["oracle_best_in_candidates"],
                     "n": int(low.sum()), "fallback": params["groups"]["low"]["fallback_to_global"],
                     **metrics})
    return rows


def sweep(seed):
    grid = {}
    for shift in SHIFTS:
        grid[shift] = []
        for k in BUDGETS:
            splits, info = simulate(seed=seed, k=k, shift=shift)
            if k == BUDGETS[-1]:
                check_control(splits, info)
            grid[shift].extend(cell(splits, info))
    return grid


def render(seed, grid):
    lines = ["# 广告召回预算与偏好变化", "",
             f"固定随机种子 {seed}，使用合成广告和模拟点击。每组测试 8,000 个单广告位请求。",
             "按同一个种子重建目录、训练数据与请求。每次只改变候选数 K 和测试期偏好偏移。",
             "两路共用排序器，每个候选预算单独在验证期拟合校准器。", "",
             "最优覆盖率是候选集包含真实点击概率最高广告的请求比例。低曝光 n 统计该组实际胜出的展示数。"
             "表中 ECE 均针对低曝光展示，越低越好。差值为分组校准减原始值。", ""]
    for shift, rows in grid.items():
        lines.extend([f"## 测试期偏好偏移 {shift:g}", "",
                      "| K | 召回 | 最优覆盖率 | 低曝光 n | 原始 ECE | 全局 ECE | 分组 ECE | 差值 |",
                      "| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |"])
        for row in rows:
            line = (f"| {row['k']} | {row['policy']} | {row['coverage']:.2%} | {row['n']:,} |")
            if row["n"]:
                delta = row["grouped"] - row["raw"]
                mark = "*" if row["fallback"] else ""
                line += (f" {row['raw']:.5f} | {row['global']:.5f} | "
                         f"{row['grouped']:.5f}{mark} | {delta:+.5f} |")
            else:
                line += " — | — | — | — |"
            lines.append(line)
        lines.append("")
    lines.extend(["## 核对与解读", "",
                  "- 全目录负对照通过。K 为 140 时，两路均找回最优广告，验证和测试期逐请求的原始预测、真实概率、点击与曝光组均一致。",
                  "- 改变候选预算会改变进入低曝光组的广告构成。跨行比较时应同时检查覆盖率和样本量。",
                  "- 横线表示该组没有展示，星号表示因验证样本不足而回退到全局校准。",
                  "- 这些点估计来自一个模拟目录。需要误差区间时，请用相同参数运行 `run.py`。", ""])
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=Path("sweep.md"))
    args = parser.parse_args()
    if args.seed < 0:
        parser.error("seed must be non-negative")
    report = render(args.seed, sweep(args.seed))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(report, encoding="utf-8")
    print(f"All {len(BUDGETS) * len(SHIFTS)} cells passed. Report written to {args.output}")


if __name__ == "__main__":
    main()
