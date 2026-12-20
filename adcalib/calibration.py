"""CTR calibration and paired, request-level uncertainty on one-slot impressions."""
from dataclasses import dataclass

import numpy as np

from models import fit_logistic, sigmoid


GROUPS = ("new", "low", "high")
EDGES = np.array([0., .025, .05, .075, .1, .15, .2, .25, .3, .4, .5, .6, .8, 1.])


@dataclass
class Impressions:
    p: np.ndarray
    y: np.ndarray
    group: np.ndarray
    truth: np.ndarray | None = None

    def __post_init__(self):
        if self.p.ndim != 1 or not len(self.p):
            raise ValueError("one probability per displayed ad required")
        if self.y.shape != self.p.shape or self.group.shape != self.p.shape:
            raise ValueError("unaligned impression columns")
        for col in (self.p, self.truth):
            if col is not None and (col.shape != self.p.shape or not np.all((col >= 0) & (col <= 1))):
                raise ValueError("probability outside [0,1]")
        if not np.isin(self.y, [0, 1]).all() or not np.isin(self.group, GROUPS).all():
            raise ValueError("require observed binary clicks and valid history groups")


def design(p):
    p = np.clip(p, 1e-6, 1. - 1e-6)
    return np.column_stack((np.ones(len(p)), np.log(p / (1. - p))))


def calibrated(validation, test):
    """Use validation outcomes only. No fitting on test labels or oracle probabilities."""
    x, xt = design(validation.p), design(test.p)
    pooled = fit_logistic(x, validation.y, np.array([0., 1.]), ridge=4.)
    global_pred = sigmoid(xt @ pooled)
    grouped = global_pred.copy()
    params = {"global": pooled.tolist(), "groups": {}}
    for group in GROUPS:
        mask, target = validation.group == group, test.group == group
        n = int(mask.sum())
        fallback = n < 50 or len(np.unique(validation.y[mask])) < 2
        w = pooled if fallback else fit_logistic(x[mask], validation.y[mask], pooled, ridge=12.)
        grouped[target] = sigmoid(xt[target] @ w)
        params["groups"][group] = {
            "n": n, "fallback_to_global": fallback, "coefficients": w.tolist()
        }
    return {"raw": test.p, "global": global_pred, "grouped": grouped}, params


def bins(p):
    return np.searchsorted(EDGES[1:-1], p, side="right")


def ece(p, y):
    """Sum of binwise absolute residual totals divided by sample size."""
    if not len(p):
        raise ValueError("ECE is undefined on an empty group")
    return float(np.abs(np.bincount(bins(p), weights=p - y)).sum() / len(p))


def summarize(p, y, truth=None):
    if not len(p):
        return {"n": 0}, []
    stats = {"n": len(p), "ctr": float(y.mean()), "predicted_ctr": float(p.mean()),
             "bias": float((p - y).mean()), "ece": ece(p, y),
             "brier": float(np.mean((p - y) ** 2))}
    if truth is not None:
        stats["oracle_ece"] = ece(p, truth)
        stats["oracle_ctr"] = float(truth.mean())
    table = []
    bucket = bins(p)
    for i in np.unique(bucket):
        mask = bucket == i
        entry = {"bin": int(i), "n": int(mask.sum()), "clicks": int(y[mask].sum()),
                 "predicted_ctr": float(p[mask].mean()), "ctr": float(y[mask].mean())}
        if truth is not None:
            entry["oracle_ctr"] = float(truth[mask].mean())
        table.append(entry)
    return stats, table


def comparison(first, second, group, rng, bootstrap):
    """Binned ECE(second) - ECE(first), resampling the *same* request IDs.

    Test ads and hence history groups may differ by policy. Resample whole
    requests, and only then subset each policy by its own selected ad.
    """
    def prepare(pred, obs):
        mask = obs.group == group if group else np.ones(len(pred), dtype=bool)
        return mask, bins(pred), pred - obs.y

    def measure(data, rows):
        mask, ids, residual = data
        rows = rows[mask[rows]]
        if not len(rows):
            return np.nan
        return np.abs(np.bincount(ids[rows], weights=residual[rows])).sum() / len(rows)

    a, b = prepare(*first), prepare(*second)
    if not a[0].any() or not b[0].any():
        return {"status": "no_support"}
    n = len(a[0])
    if n != len(b[0]):
        raise ValueError("paired comparisons require aligned requests")
    full = np.arange(n)
    delta = np.empty(bootstrap)
    for i in range(bootstrap):
        rows = rng.integers(0, n, size=n, dtype=np.int32)
        delta[i] = measure(b, rows) - measure(a, rows)
    valid = delta[np.isfinite(delta)]
    return {"delta_ece": float(measure(b, full) - measure(a, full)), "valid_resamples": len(valid),
            "ci95": np.quantile(valid, [.025, .975]).tolist() if len(valid) else None}


def evaluate(splits, rng, bootstrap, paired):
    result = {"metrics": {}, "calibrators": {}, "diagnostics": {}, "comparisons": {},
              "bin_edges": EDGES.tolist(), "bootstrap": bootstrap}
    estimates = {}
    for policy, (validation, test) in splits.items():
        predictions, params = calibrated(validation, test)
        result["calibrators"][policy] = params
        for method, p in predictions.items():
            name = f"{policy}/{method}"
            estimates[name] = (p, test)
            metrics, bins_all = summarize(p, test.y, test.truth)
            details = {"all": {"statistics": metrics.copy(), "bins": bins_all}}
            for group in GROUPS:
                keep = test.group == group
                truth = test.truth[keep] if test.truth is not None else None
                sub, table = summarize(p[keep], test.y[keep], truth)
                details[group] = {"statistics": sub, "bins": table}
                metrics[f"{group}_n"] = sub["n"]
                for key in ("ece", "bias", "brier"):
                    if key in sub:
                        metrics[f"{group}_{key}"] = sub[key]
            result["metrics"][name] = metrics
            result["diagnostics"][name] = details

    def compare(before, after, group=None):
        key = f"{after} minus {before} ({group or 'all'})"
        result["comparisons"][key] = comparison(
            estimates[before], estimates[after], group, rng, bootstrap)

    for policy in splits:
        compare(policy + "/raw", policy + "/grouped")
        compare(policy + "/raw", policy + "/grouped", "low")
    if paired:
        compare("two_tower/raw", "autoregressive/raw")
        compare("two_tower/raw", "autoregressive/raw", "low")
    return result
