"""A randomized historical policy and two paired forward simulations."""
import csv
from collections import defaultdict

import numpy as np

from calibration import GROUPS, Impressions
from models import Decoder, TwoTower, fit_logistic, item_vectors, rank_features, select, sigmoid


def requests(rng, n, categories):
    interest = rng.dirichlet(np.full(categories, .15), size=n)
    return np.column_stack((interest, rng.uniform(-1., 1., size=(n, 2)), np.ones(n)))


def true_ctr(x, items, categories, latent, shift, logged=None):
    """Counterfactual response surface, hidden from retrieval and ranking."""
    if logged is None:
        affinity = x[:, :categories] @ items[:, :categories].T
        a, b, quality = items[:, categories:].T
        price, novelty = x[:, -3, None], x[:, -2, None]
    else:
        chosen = items[logged]
        affinity = (x[:, :categories] * chosen[:, :categories]).sum(axis=1)
        a, b, quality = chosen[:, categories:].T
        latent = latent[logged]
        price, novelty = x[:, -3], x[:, -2]
    price_fit, novelty_fit = price * a, novelty * b
    return sigmoid(-3.25 + 3.0 * affinity + .55 * quality + .65 * price_fit
                   + .7 * novelty_fit + .55 * affinity * novelty_fit
                   + latent + shift * b)


def simulate(seed=42, train_n=45000, validation_n=6000, test_n=8000, k=12,
             categories=10, slots=14, shift=.15):
    """Train only from logged historical impressions. All periods have one slot."""
    if categories < 2 or slots < 5 or min(train_n, validation_n, test_n) < 1:
        raise ValueError("insufficient dimensions for the synthetic experiment")
    # Independent streams prevent a change in test size from altering fitted parameters.
    seeds = np.random.SeedSequence(seed).spawn(5)
    catalog_rng, train_rng, fit_rng, val_rng, test_rng = map(np.random.default_rng, seeds)
    attrs = catalog_rng.uniform(-1., 1., (categories, slots, 3))
    all_items = item_vectors(attrs)
    # Two unseen items per category first become eligible in validation.
    historical = attrs[:, :-2]
    old_items = item_vectors(historical)
    old_ids = np.arange(len(all_items)).reshape(categories, slots)[:, :-2].ravel()
    # Exposure propensity and latent ad quality are correlated. This creates
    # selection bias without directly changing scores according to policy.
    popularity = catalog_rng.uniform(-1., 1., (categories, slots))
    latent = .65 * popularity.ravel() + catalog_rng.normal(0., .18, len(all_items))
    propensity = np.exp(1.9 * popularity[:, :-2].ravel())
    x = requests(train_rng, train_n, categories)
    logged = train_rng.choice(len(old_items), size=train_n, p=propensity / propensity.sum())
    # Calculate a potential label for the displayed ad only.
    prob = true_ctr(x, old_items, categories, latent[old_ids], 0., logged)
    clicks = train_rng.random(train_n) < prob
    if clicks.sum() < categories or clicks.all():
        raise ValueError("insufficient historical clicks or non-clicks")
    exposure = np.bincount(old_ids[logged], minlength=len(all_items))
    cutoff = float(np.median(exposure[exposure > 0]))
    groups = np.where(exposure == 0, "new", np.where(exposure <= cutoff, "low", "high"))

    tower = TwoTower.fit(x[clicks], old_items, logged[clicks], fit_rng)
    decoder = Decoder.fit(x[clicks], historical, logged[clicks])
    features = rank_features(x, old_items, logged, categories)
    ranker = fit_logistic(features, clicks, np.zeros(features.shape[1]), ridge=4.)
    info = {"historical_impressions": train_n, "historical_clicks": int(clicks.sum()),
            "low_exposure_cutoff": cutoff, "catalog_counts": {
                g: int(np.sum(groups == g)) for g in GROUPS},
            "ranker_weights": ranker.tolist(), "categories": categories, "slots": slots,
            "test_shift": shift, "candidate_count": k}

    def forward(n, rng, drift):
        x = requests(rng, n, categories)
        truth = true_ctr(x, all_items, categories, latent, drift)
        # Shared potential outcomes: same request + same ad => same click.
        potential = rng.random(truth.shape) < truth
        rows = np.arange(n)
        top_ad = truth.argmax(axis=1)
        both, diagnostics, candidates = {}, {}, {}
        for policy, probs in (("two_tower", tower.probabilities(x, all_items)),
                              ("autoregressive", decoder.probabilities(x, attrs))):
            ids, ad, p = select(x, all_items, probs, ranker, categories, k)
            both[policy] = Impressions(p, potential[rows, ad], groups[ad], truth[rows, ad])
            candidates[policy] = ids
            diagnostics[policy] = {
                "oracle_best_in_candidates": float((ids == top_ad[:, None]).any(axis=1).mean()),
                "oracle_regret": float((truth[rows, top_ad] - truth[rows, ad]).mean()),
                "candidate_group_shares": {g: float(np.mean(groups[ids] == g)) for g in GROUPS},
            }
        overlap = candidates["two_tower"][:, :, None] == candidates["autoregressive"][:, None, :]
        diagnostics["shared_fraction_at_k"] = float(overlap.any(axis=2).mean())
        return both, diagnostics

    valid, _ = forward(validation_n, val_rng, 0.)
    test, diagnostics = forward(test_n, test_rng, shift)
    info["retrieval"] = diagnostics
    return {key: (valid[key], test[key]) for key in test}, info


def read_logged(path):
    """One observed impression per request. Never impute outcomes for other policies."""
    data = defaultdict(lambda: defaultdict(list))
    seen = set()
    max_val, min_test = None, None
    required = {"split", "timestamp", "request_id", "policy", "group", "prob", "clicked"}
    with open(path, newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        if not required.issubset(reader.fieldnames or ()):
            raise ValueError("missing columns: " + ", ".join(sorted(required - set(reader.fieldnames or ()))))
        for line, row in enumerate(reader, 2):
            if any(not (row[c] or "").strip() for c in required):
                raise ValueError(f"line {line}: missing impression data")
            policy, split, request = row["policy"], row["split"], row["request_id"]
            if split not in ("validation", "test") or "/" in policy:
                raise ValueError(f"line {line}: invalid policy or split")
            if request in seen:
                raise ValueError(f"line {line}: request_id must be globally unique")
            seen.add(request)
            timestamp = int(row["timestamp"])
            if split == "validation":
                max_val = timestamp if max_val is None else max(max_val, timestamp)
            else:
                min_test = timestamp if min_test is None else min(min_test, timestamp)
            data[policy][split].append((float(row["prob"]), int(row["clicked"]), row["group"]))
    if max_val is None or min_test is None or max_val >= min_test:
        raise ValueError("all validation timestamps must precede all test timestamps")
    result = {}
    for policy, parts in data.items():
        if len(parts) != 2:
            raise ValueError(f"missing validation or test for {policy}")
        result[policy] = tuple(Impressions(*(np.array(col) for col in zip(*parts[split])))
                               for split in ("validation", "test"))
    return result
