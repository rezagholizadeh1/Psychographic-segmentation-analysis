"""Describe segments and test how they relate to demographics and stated preference."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from sklearn.model_selection import RepeatedStratifiedKFold, cross_validate
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder


# ---- profiling on the clustering variables ---------------------------------------
def segment_profile(z: pd.DataFrame, labels) -> pd.DataFrame:
    """Mean standardised score of every scale within every segment."""
    return z.groupby(np.asarray(labels)).mean()


def anova_table(scores: pd.DataFrame, labels) -> pd.DataFrame:
    """One-way ANOVA per scale with eta-squared (share of variance between segments)."""
    labels = np.asarray(labels)
    rows = []
    for c in scores.columns:
        groups = [scores.loc[labels == g, c] for g in np.unique(labels)]
        f, p = stats.f_oneway(*groups)
        grand = scores[c].mean()
        ss_between = sum(len(g) * (g.mean() - grand) ** 2 for g in groups)
        ss_total = ((scores[c] - grand) ** 2).sum()
        rows.append({"scale": c, "F": f, "p_value": p, "eta_squared": ss_between / ss_total})
    return pd.DataFrame(rows).set_index("scale")


def name_segments(profile_z: pd.DataFrame, high: float = 0.5, low: float = -0.5) -> dict[int, str]:
    """Automatic descriptive labels from the standardised profile, e.g. 'High economy & practicality'."""
    names = {}
    for seg, row in profile_z.iterrows():
        hi = [c for c in row.sort_values(ascending=False).index if row[c] >= high][:2]
        lo = [c for c in row.sort_values().index if row[c] <= low][:1]
        parts = []
        if hi:
            parts.append("High " + " & ".join(hi))
        if lo:
            parts.append("low " + lo[0])
        names[seg] = ", ".join(parts) if parts else "Average on all scales"
    return names


# ---- association with categorical variables ----------------------------------------
def cramers_v(table: pd.DataFrame, bias_correct: bool = True) -> float:
    t = table.to_numpy()
    n = t.sum()
    chi2 = stats.chi2_contingency(t, correction=False)[0]
    r, k = t.shape
    phi2 = chi2 / n
    if not bias_correct:
        return float(np.sqrt(phi2 / min(r - 1, k - 1)))
    phi2c = max(0.0, phi2 - (k - 1) * (r - 1) / (n - 1))
    rc, kc = r - (r - 1) ** 2 / (n - 1), k - (k - 1) ** 2 / (n - 1)
    return float(np.sqrt(phi2c / min(kc - 1, rc - 1)))


def association(labels, other: pd.Series) -> dict:
    """Chi-square test of independence, bias-corrected Cramer's V and adjusted standardised residuals."""
    table = pd.crosstab(pd.Series(np.asarray(labels), name="segment"), pd.Series(other.to_numpy(), name=other.name))
    chi2, p, dof, expected = stats.chi2_contingency(table.to_numpy(), correction=False)
    n = table.to_numpy().sum()
    row = table.sum(axis=1).to_numpy()[:, None] / n
    col = table.sum(axis=0).to_numpy()[None, :] / n
    resid = (table.to_numpy() - expected) / np.sqrt(expected * (1 - row) * (1 - col))
    return {"table": table, "chi2": chi2, "dof": dof, "p_value": p, "cramers_v": cramers_v(table),
            "adj_residuals": pd.DataFrame(resid, index=table.index, columns=table.columns)}


def agreement_permutation_test(a, b, n_perm: int = 2000, seed: int = 0) -> pd.DataFrame:
    """ARI and NMI between two partitions with a permutation p-value (labels of b shuffled)."""
    a, b = np.asarray(a), np.asarray(b)
    rng = np.random.default_rng(seed)
    obs = {"ARI": adjusted_rand_score(a, b), "NMI": normalized_mutual_info_score(a, b)}
    null = {"ARI": [], "NMI": []}
    for _ in range(n_perm):
        bp = rng.permutation(b)
        null["ARI"].append(adjusted_rand_score(a, bp))
        null["NMI"].append(normalized_mutual_info_score(a, bp))
    rows = []
    for m in obs:
        arr = np.array(null[m])
        rows.append({"measure": m, "observed": obs[m], "null_mean": arr.mean(), "null_p95": np.quantile(arr, 0.95),
                     "p_value": (1 + (arr >= obs[m]).sum()) / (n_perm + 1)})
    return pd.DataFrame(rows).set_index("measure")


# ---- predictive value -----------------------------------------------------------
def predictive_value(df: pd.DataFrame, target: str, feature_sets: dict[str, list[str]], numeric: set[str] | None = None,
                     n_splits: int = 5, n_repeats: int = 10, seed: int = 0) -> pd.DataFrame:
    """Cross-validated accuracy and log loss of multinomial logistic regressions that predict ``target``
    from different feature sets, against a prior-only baseline. Lower log loss is better."""
    numeric = numeric or set()
    y = df[target]
    cv = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=seed)
    rows = []

    def score(model, X):
        res = cross_validate(model, X, y, cv=cv, scoring=("accuracy", "neg_log_loss"))
        return res["test_accuracy"], -res["test_neg_log_loss"]

    acc, ll = score(DummyClassifier(strategy="prior"), df[[target]])
    rows.append({"features": "none (class prior only)", "accuracy": acc.mean(), "accuracy_sd": acc.std(),
                 "log_loss": ll.mean(), "log_loss_sd": ll.std()})
    for name, cols in feature_sets.items():
        cat = [c for c in cols if c not in numeric]
        num = [c for c in cols if c in numeric]
        pre = ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore"), cat)] + ([("num", "passthrough", num)] if num else []))
        model = make_pipeline(pre, LogisticRegression(max_iter=2000, C=1.0))
        acc, ll = score(model, df[cols])
        rows.append({"features": name, "accuracy": acc.mean(), "accuracy_sd": acc.std(),
                     "log_loss": ll.mean(), "log_loss_sd": ll.std()})
    return pd.DataFrame(rows).set_index("features")


def relabel_by_size(labels) -> np.ndarray:
    """Renumber clusters 0, 1, 2, ... from the largest to the smallest so results are reproducible across runs."""
    labels = np.asarray(labels)
    order = pd.Series(labels).value_counts().index
    mapping = {old: new for new, old in enumerate(order)}
    return np.array([mapping[x] for x in labels])
