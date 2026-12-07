"""Small statistics helpers for the downstream experiments."""
from __future__ import annotations
import numpy as np
from scipy import stats as st


def bootstrap_ci(x, n_boot=2000, alpha=0.05, seed=0, fn=np.mean):
    x = np.asarray(x, float)
    if len(x) == 0:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    b = [fn(x[rng.integers(0, len(x), len(x))]) for _ in range(n_boot)]
    return (float(np.percentile(b, 100 * alpha / 2)), float(np.percentile(b, 100 * (1 - alpha / 2))))


def diff_ci(correct_a, correct_b, n_boot=2000, seed=0):
    """CI of acc(a)-acc(b) for two independent samples of 0/1 outcomes."""
    a, b = np.asarray(correct_a, float), np.asarray(correct_b, float)
    rng = np.random.default_rng(seed)
    d = [a[rng.integers(0, len(a), len(a))].mean() - b[rng.integers(0, len(b), len(b))].mean()
         for _ in range(n_boot)]
    return float(a.mean() - b.mean()), (float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5)))


def two_proportion_z(correct_a, correct_b):
    a, b = np.asarray(correct_a, float), np.asarray(correct_b, float)
    p = (a.sum() + b.sum()) / (len(a) + len(b))
    se = np.sqrt(p * (1 - p) * (1 / len(a) + 1 / len(b)))
    z = (a.mean() - b.mean()) / se if se > 0 else 0.0
    return float(z), float(2 * (1 - st.norm.cdf(abs(z))))


def mcnemar(correct_a, correct_b):
    """Exact McNemar test for paired 0/1 outcomes on the same items."""
    a, b = np.asarray(correct_a, bool), np.asarray(correct_b, bool)
    n01, n10 = int((~a & b).sum()), int((a & ~b).sum())
    n = n01 + n10
    return (n01, n10, 1.0 if n == 0 else float(st.binomtest(min(n01, n10), n, 0.5).pvalue))
