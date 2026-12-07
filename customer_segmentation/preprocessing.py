"""Scale construction, reliability and standardisation."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .simulate import ITEMS_PER_SCALE, SCALES


def scale_items(scale: str) -> list[str]:
    return [f"{scale}_{i}" for i in range(1, ITEMS_PER_SCALE + 1)]


def cronbach_alpha(items: pd.DataFrame) -> float:
    """Cronbach's alpha = k/(k-1) * (1 - sum(item variances) / variance of the sum score)."""
    items = items.dropna()
    k = items.shape[1]
    if k < 2:
        return float("nan")
    item_var = items.var(axis=0, ddof=1).sum()
    total_var = items.sum(axis=1).var(ddof=1)
    return float(k / (k - 1) * (1 - item_var / total_var))


def reliability_table(df: pd.DataFrame) -> pd.DataFrame:
    """Alpha, mean inter-item correlation and weakest corrected item-total correlation for every scale."""
    rows = []
    for s in SCALES:
        items = df[scale_items(s)]
        corr = items.corr().to_numpy()
        mean_r = corr[np.triu_indices_from(corr, k=1)].mean()
        total = items.sum(axis=1)
        item_total = [items[c].corr(total - items[c]) for c in items.columns]
        rows.append({"scale": s, "n_items": items.shape[1], "alpha": cronbach_alpha(items),
                     "mean_inter_item_r": mean_r, "min_item_total_r": min(item_total)})
    return pd.DataFrame(rows).set_index("scale")


def scale_scores(df: pd.DataFrame) -> pd.DataFrame:
    """Mean of the items of each scale (1-7)."""
    return pd.DataFrame({s: df[scale_items(s)].mean(axis=1) for s in SCALES})


def standardise(x: pd.DataFrame) -> pd.DataFrame:
    return (x - x.mean()) / x.std(ddof=0)
