"""Trainable content towers, an autoregressive ad decoder and a fixed CTR ranker."""
from dataclasses import dataclass

import numpy as np


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -40., 40.)))


def softmax(scores):
    exp = np.exp(scores - scores.max(axis=-1, keepdims=True))
    return exp / exp.sum(axis=-1, keepdims=True)


def fit_logistic(x, y, prior, ridge):
    """Penalized Bernoulli MLE, sum loss. The prior also stabilizes tiny cohorts."""
    w = prior.copy()
    eye = np.eye(len(w))
    for _ in range(40):
        p = sigmoid(x @ w)
        grad = x.T @ (p - y) + ridge * (w - prior)
        hess = (x.T * (p * (1. - p))) @ x + ridge * eye
        step = np.linalg.solve(hess, grad)
        # Dampen the step if a small or nearly separated sample has low curvature.
        w -= step / max(1., np.max(np.abs(step)) / 2.)
        if np.max(np.abs(step)) < 1e-8:
            break
    return w


def adam(weights, gradients, steps=55, lr=0.045):
    m, v = ([np.zeros_like(w) for w in weights] for _ in range(2))
    for t in range(1, steps + 1):
        for i, g in enumerate(gradients(*weights)):
            m[i] = .9 * m[i] + .1 * g
            v[i] = .999 * v[i] + .001 * g * g
            weights[i] -= lr * (m[i] / (1. - .9**t)) / (np.sqrt(v[i] / (1. - .999**t)) + 1e-8)


@dataclass
class TwoTower:
    query: np.ndarray
    item: np.ndarray

    @classmethod
    def fit(cls, x, items, labels, rng, rank=6):
        """Maximize likelihood of the clicked ad in the training catalog."""
        q = rng.normal(0., .1, (x.shape[1], rank))
        a = rng.normal(0., .1, (items.shape[1], rank))

        def gradients(q, a):
            u, v = x @ q, items @ a
            err = softmax(u @ v.T)
            err[np.arange(len(labels)), labels] -= 1.
            err /= len(labels)
            return x.T @ (err @ v) + .001 * q, items.T @ (err.T @ u) + .001 * a

        adam([q, a], gradients)
        return cls(q, a)

    def probabilities(self, x, items):
        return softmax((x @ self.query) @ (items @ self.item).T)


@dataclass
class Decoder:
    prefix: np.ndarray
    child: np.ndarray

    @classmethod
    def fit(cls, x, attrs, labels):
        """Each valid code is (category, within-category slot).

        attrs has shape (categories, slots, features). A category-specific
        content head lets the decoder score new slots with known attributes.
        """
        n, d = x.shape
        categories, slots, f = attrs.shape
        parent, slot = np.divmod(labels, slots)
        w = np.zeros((d, categories))
        h = np.zeros((categories, d, f))

        def gradients(w, h):
            err = softmax(x @ w)
            err[np.arange(n), parent] -= 1.
            grad = .001 * h
            # Teacher forcing: only the observed prefix contributes a suffix loss.
            for c in range(categories):
                mask = parent == c
                z = x[mask]
                if not len(z):
                    continue
                diff = softmax(z @ h[c] @ attrs[c].T)
                diff[np.arange(len(z)), slot[mask]] -= 1.
                grad[c] += z.T @ (diff @ attrs[c]) / n
            return x.T @ err / n + .001 * w, grad

        adam([w, h], gradients)
        return cls(w, h)

    def probabilities(self, x, attrs):
        # Exact decoding: enumerate the catalog trie, with no approximate pruning.
        first = softmax(x @ self.prefix)
        p = np.empty((len(x), *attrs.shape[:2]))
        for c in range(attrs.shape[0]):
            p[:, c] = first[:, c, None] * softmax(x @ self.child[c] @ attrs[c].T)
        return p.reshape(len(x), -1)


def item_vectors(attrs):
    categories, slots, _ = attrs.shape
    onehot = np.repeat(np.eye(categories), slots, axis=0)
    return np.column_stack((onehot, attrs.reshape(len(onehot), -1)))


def rank_features(x, items, ids, categories):
    """One shared, deliberately incomplete CTR model. No exposure history."""
    topic, attrs = items[ids, :categories], items[ids, categories:]
    affinity = (x[:, :categories] * topic).sum(axis=1)
    return np.column_stack((np.ones(len(ids)), affinity, attrs,
                            attrs[:, 0] * x[:, -3], attrs[:, 1] * x[:, -2]))


def select(x, items, probabilities, ranker, categories, k):
    if not 1 <= k <= len(items):
        raise ValueError("candidate count outside the eligible catalog")
    candidates = np.argsort(-probabilities, axis=1, kind="stable")[:, :k]
    features = rank_features(np.repeat(x, k, axis=0), items, candidates.ravel(), categories)
    scores = sigmoid(features @ ranker).reshape(candidates.shape)
    rows = np.arange(len(x))
    # Calibration is post-selection; it can never change this winner.
    winner = scores.argmax(axis=1)
    return candidates, candidates[rows, winner], scores[rows, winner]
