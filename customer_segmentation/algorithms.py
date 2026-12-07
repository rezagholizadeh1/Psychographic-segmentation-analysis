"""Compare clustering algorithms on the same data (partitioning, hierarchical linkages, mixture model)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.mixture import GaussianMixture


def fit_all(X, k: int, seed: int = 0) -> dict[str, np.ndarray]:
    X = np.asarray(X, float)
    labels = {"k-means": KMeans(k, n_init=30, random_state=seed).fit_predict(X)}
    for link in ("ward", "complete", "average", "single"):
        labels[f"hierarchical ({link})"] = AgglomerativeClustering(n_clusters=k, linkage=link).fit_predict(X)
    labels["Gaussian mixture (diag)"] = GaussianMixture(k, covariance_type="diag", n_init=10, random_state=seed).fit_predict(X)
    return labels


def compare_algorithms(X, k: int, seed: int = 0) -> pd.DataFrame:
    X = np.asarray(X, float)
    labels = fit_all(X, k, seed)
    ref = labels["k-means"]
    rows = []
    for name, lab in labels.items():
        sizes = np.bincount(lab) / len(lab)
        rows.append({"algorithm": name, "silhouette": silhouette_score(X, lab),
                     "smallest_cluster_share": sizes.min(), "ari_vs_kmeans": adjusted_rand_score(ref, lab)})
    return pd.DataFrame(rows).set_index("algorithm")


def agreement_matrix(labels: dict[str, np.ndarray]) -> pd.DataFrame:
    names = list(labels)
    m = np.array([[adjusted_rand_score(labels[a], labels[b]) for b in names] for a in names])
    return pd.DataFrame(m, index=names, columns=names)
