"""Plots for the segmentation walkthrough."""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.decomposition import PCA

BLUE, ORANGE, GREY = "#2F5D8A", "#D1603D", "#8A8F98"


def style() -> None:
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.titleweight": "bold", "axes.titlesize": 12})


def plot_k_selection(idx: pd.DataFrame, gap: pd.DataFrame, chosen_gap: int, stab: pd.DataFrame):
    fig, axes = plt.subplots(1, 4, figsize=(16, 3.6))
    axes[0].plot(idx.index, idx["inertia"], "o-", color=BLUE)
    axes[0].set(title="Elbow (within-cluster SS)", xlabel="k")
    axes[1].plot(idx.index, idx["silhouette"], "o-", color=BLUE)
    axes[1].axvline(idx["silhouette"].idxmax(), color=ORANGE, ls="--")
    axes[1].set(title="Silhouette (higher is better)", xlabel="k")
    axes[2].errorbar(gap.index, gap["gap"], yerr=gap["s"], fmt="o-", color=BLUE, capsize=3)
    axes[2].axvline(chosen_gap, color=ORANGE, ls="--")
    axes[2].set(title="Gap statistic", xlabel="k")
    axes[3].fill_between(stab.index, stab["p05"], stab["p95"], color=BLUE, alpha=0.2)
    axes[3].plot(stab.index, stab["mean_ari"], "o-", color=BLUE)
    axes[3].set(title="Bootstrap stability (ARI)", xlabel="k", ylim=(0, 1.02))
    fig.tight_layout()
    return fig


def plot_pca(X, labels, names: dict | None = None):
    pca = PCA(n_components=2).fit(X)
    p = pca.transform(X)
    fig, ax = plt.subplots(figsize=(6.4, 5))
    for g in np.unique(labels):
        m = np.asarray(labels) == g
        ax.scatter(p[m, 0], p[m, 1], s=20, alpha=0.75, label=(names or {}).get(g, f"Segment {g}"))
    ax.set(xlabel=f"PC1 ({pca.explained_variance_ratio_[0]:.0%})", ylabel=f"PC2 ({pca.explained_variance_ratio_[1]:.0%})",
           title="Respondents in the first two principal components")
    ax.legend(fontsize=8, loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False)
    fig.tight_layout()
    return fig


def plot_profile(profile_z: pd.DataFrame, names: dict, sizes: pd.Series):
    data = profile_z.copy()
    data.index = [f"{names[i]}  (n={sizes[i]}, {sizes[i] / sizes.sum():.0%})" for i in data.index]
    fig, ax = plt.subplots(figsize=(11, 0.9 * len(data) + 2.0))
    lim = max(1.0, np.abs(data.to_numpy()).max())
    sns.heatmap(data, annot=True, fmt=".2f", cmap="RdBu_r", center=0, vmin=-lim, vmax=lim, linewidths=0.5,
                cbar_kws={"label": "mean z-score"}, ax=ax)
    ax.set_title("Segment profiles on the lifestyle scales")
    ax.set_xlabel("")
    ax.tick_params(axis="x", rotation=30)
    plt.setp(ax.get_xticklabels(), ha="right")
    fig.tight_layout()
    return fig


def plot_residuals(res: pd.DataFrame, title: str):
    fig, ax = plt.subplots(figsize=(1.5 * res.shape[1] + 2.5, 0.7 * res.shape[0] + 1.6))
    lim = max(3.0, np.abs(res.to_numpy()).max())
    sns.heatmap(res, annot=True, fmt=".1f", cmap="RdBu_r", center=0, vmin=-lim, vmax=lim, linewidths=0.5,
                cbar_kws={"label": "adjusted residual (|z|>2 notable)"}, ax=ax)
    ax.set_title(title)
    ax.set_ylabel("segment")
    fig.tight_layout()
    return fig


def plot_predictive(tbl: pd.DataFrame):
    """Dot plots with +/- 1 SD across CV folds (axes start where the data do, so differences are visible)."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 0.55 * len(tbl) + 1.8), sharey=True)
    y = np.arange(len(tbl))
    for ax, col, sd, color, title in ((axes[0], "accuracy", "accuracy_sd", BLUE, "Cross-validated accuracy (higher is better)"),
                                      (axes[1], "log_loss", "log_loss_sd", ORANGE, "Cross-validated log loss (lower is better)")):
        ax.errorbar(tbl[col], y, xerr=tbl[sd], fmt="o", color=color, ecolor=color, capsize=4, markersize=7)
        ax.axvline(tbl[col].iloc[0], color=GREY, ls=":", lw=1)
        ax.set_yticks(y, tbl.index)
        ax.set_title(title)
    axes[0].invert_yaxis()  # axes share y: invert once so the baseline is on top
    fig.tight_layout()
    return fig
