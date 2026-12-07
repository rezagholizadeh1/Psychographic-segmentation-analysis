"""Simulate a psychographic survey of prospective buyers of a new small city car.

The data are SYNTHETIC. Respondents are drawn from four planted segments that differ
in their lifestyle profile (24 seven-point agreement items, four per scale), plus
demographics and a stated preference between three concept versions. Because the
true segment of every respondent is known, the analysis can be validated against it
(something real survey data never allow).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

SCALES = ("economy", "practicality", "style", "performance", "safety", "status")
ITEMS_PER_SCALE = 4

# latent mean (1-7 scale) of each scale within each planted segment
SEGMENT_PROFILES: dict[str, dict[str, float]] = {
    "pragmatic_savers":   dict(economy=5.7, practicality=5.4, style=3.0, performance=2.6, safety=4.2, status=2.5),
    "style_seekers":      dict(economy=3.0, practicality=3.6, style=5.8, performance=4.0, safety=3.8, status=5.6),
    "safety_first":       dict(economy=4.3, practicality=5.3, style=3.3, performance=2.8, safety=5.9, status=3.2),
    "thrill_seekers":     dict(economy=3.2, practicality=3.0, style=5.0, performance=5.9, safety=2.9, status=4.4),
}
SEGMENT_SHARES = (0.32, 0.24, 0.26, 0.18)

# demographics: P(category | segment), deliberately only loosely related to segment
AGE_GROUPS = ["18-29", "30-44", "45-59", "60+"]
HOUSEHOLD = ["single", "couple", "family_with_children"]
INCOME = ["low", "middle", "high"]
VERSIONS = ["A_compact", "B_sport", "C_family"]
_DEMO = {
    "pragmatic_savers": dict(age=[0.20, 0.30, 0.28, 0.22], hh=[0.30, 0.32, 0.38], inc=[0.40, 0.45, 0.15]),
    "style_seekers":    dict(age=[0.42, 0.34, 0.16, 0.08], hh=[0.50, 0.30, 0.20], inc=[0.22, 0.43, 0.35]),
    "safety_first":     dict(age=[0.10, 0.40, 0.35, 0.15], hh=[0.12, 0.23, 0.65], inc=[0.25, 0.50, 0.25]),
    "thrill_seekers":   dict(age=[0.45, 0.35, 0.15, 0.05], hh=[0.48, 0.30, 0.22], inc=[0.28, 0.40, 0.32]),
}
# stated preference between concept versions given segment (moderate, not perfect, association)
_PREF = {
    "pragmatic_savers": [0.52, 0.12, 0.36],
    "style_seekers":    [0.42, 0.40, 0.18],
    "safety_first":     [0.22, 0.08, 0.70],
    "thrill_seekers":   [0.20, 0.64, 0.16],
}


def item_columns() -> list[str]:
    return [f"{s}_{i}" for s in SCALES for i in range(1, ITEMS_PER_SCALE + 1)]


def simulate_survey(n: int = 320, seed: int = 11, return_truth: bool = False):
    """Return a respondent-level DataFrame (and the planted segment labels if ``return_truth``)."""
    rng = np.random.default_rng(seed)
    names = list(SEGMENT_PROFILES)
    seg = rng.choice(len(names), size=n, p=SEGMENT_SHARES)

    data: dict[str, np.ndarray] = {}
    for s in SCALES:
        centre = np.array([SEGMENT_PROFILES[names[k]][s] for k in seg])
        person = centre + rng.normal(0, 0.75, n)                  # respondent-level latent score
        for i in range(1, ITEMS_PER_SCALE + 1):
            item = person + rng.normal(0, 1.10, n)                # item-level noise
            data[f"{s}_{i}"] = np.clip(np.round(item), 1, 7).astype(int)

    def draw(key: str, labels: list[str]) -> np.ndarray:
        return np.array([rng.choice(labels, p=_DEMO[names[k]][key]) for k in seg])

    df = pd.DataFrame({
        "respondent_id": np.arange(1, n + 1),
        "gender": rng.choice(["female", "male"], size=n, p=[0.52, 0.48]),
        "age_group": draw("age", AGE_GROUPS),
        "household": draw("hh", HOUSEHOLD),
        "income": draw("inc", INCOME),
        "first_car": rng.choice(["yes", "no"], size=n, p=[0.28, 0.72]),
    })
    for col, v in data.items():
        df[col] = v
    df["preferred_version"] = [rng.choice(VERSIONS, p=_PREF[names[k]]) for k in seg]

    if return_truth:
        return df, pd.Series([names[k] for k in seg], name="true_segment")
    return df
