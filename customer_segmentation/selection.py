"""Choosing the number of segments: internal indices, gap statistic and bootstrap stability.

No single index decides k. Good practice is to look for agreement between
(i) compactness/separation indices, (ii) a null-model benchmark (the gap statistic)
and (iii) the stability of the solution under resampling, then add managerial
interpretability and size of the segments.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, calinski_harabasz_score, davies_bouldin_score, silhouette_score


def evaluate_k(X, k_range=range(2, 9), n_init: int = 20, seed: int = 0) -> pd.DataFrame:
    rows = []
    for k in k_range:
        km = KMeans(n_clusters=k, n_init=n_init, random_state=seed).fit(X)
        rows.append({"k": k, "inertia": km.inertia_,
                     "silhouette": silhouette_score(X, km.labels_),
                     "calinski_harabasz": calinski_harabasz_score(X, km.labels_),
                     "davies_bouldin": davies_bouldin_score(X, km.labels_)})
    return pd.DataFrame(rows).set_index("k")


def gap_statistic(X, k_range=range(1, 9), n_refs: int = 25, n_init: int = 10, seed: int = 0):
    """Tibshirani, Walther & Hastie (2001). Returns (table, k chosen by the 'first k with gap(k) >= gap(k+1) - s(k+1)' rule)."""
    X = np.asarray(X, float)
    rng = np.random.default_rng(seed)
    lo, hi = X.min(axis=0), X.max(axis=0)
    ks = list(k_range)
    log_w = np.array([np.log(KMeans(k, n_init=n_init, random_state=seed).fit(X).inertia_) for k in ks])
    ref = np.zeros((n_refs, len(ks)))
    for b in range(n_refs):
        Xb = rng.uniform(lo, hi, size=X.shape)
        for j, k in enumerate(ks):
            ref[b, j] = np.log(KMeans(k, n_init=3, random_state=seed + b).fit(Xb).inertia_)
    gap = ref.mean(axis=0) - log_w
    s = ref.std(axis=0, ddof=0) * np.sqrt(1 + 1 / n_refs)
    table = pd.DataFrame({"gap": gap, "s": s}, index=pd.Index(ks, name="k"))
    chosen = next((ks[j] for j in range(len(ks) - 1) if gap[j] >= gap[j + 1] - s[j + 1]), ks[-1])
    return table, chosen


def bootstrap_stability(X, k_range=range(2, 9), n_boot: int = 100, seed: int = 0) -> pd.DataFrame:
    """Agreement (ARI) between the full-sample partition and partitions fitted on bootstrap samples
    and then applied to all respondents. 1 = perfectly reproducible, ~0 = arbitrary."""
    X = np.asarray(X, float)
    rng = np.random.default_rng(seed)
    rows = []
    for k in k_range:
        base = KMeans(k, n_init=20, random_state=seed).fit(X).labels_
        for b in range(n_boot):
            idx = rng.integers(0, len(X), len(X))
            lab = KMeans(k, n_init=5, random_state=seed + b).fit(X[idx]).predict(X)
            rows.append({"k": k, "boot": b, "ari": adjusted_rand_score(base, lab)})
    return pd.DataFrame(rows)


def summarise_stability(boot: pd.DataFrame) -> pd.DataFrame:
    g = boot.groupby("k")["ari"]
    return pd.DataFrame({"mean_ari": g.mean(), "p05": g.quantile(0.05), "p95": g.quantile(0.95)})
