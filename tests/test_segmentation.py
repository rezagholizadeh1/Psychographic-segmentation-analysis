import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import make_blobs

from customer_segmentation import (agreement_permutation_test, anova_table, association, bootstrap_stability,
                                   cramers_v, cronbach_alpha, evaluate_k, gap_statistic, name_segments,
                                   predictive_value, relabel_by_size, reliability_table, scale_scores,
                                   simulate_survey, standardise, summarise_stability)
from customer_segmentation.simulate import item_columns


# ---- simulation -------------------------------------------------------------------
def test_simulation_is_reproducible_and_well_formed():
    a, b = simulate_survey(100, seed=3), simulate_survey(100, seed=3)
    pd.testing.assert_frame_equal(a, b)
    items = a[item_columns()]
    assert items.shape == (100, 24)
    assert items.min().min() >= 1 and items.max().max() <= 7
    assert a["preferred_version"].isin(["A_compact", "B_sport", "C_family"]).all()


def test_truth_labels_returned_on_request():
    df, truth = simulate_survey(200, seed=1, return_truth=True)
    assert len(truth) == len(df) and truth.nunique() == 4


# ---- reliability ------------------------------------------------------------------
def test_cronbach_alpha_extremes():
    rng = np.random.default_rng(0)
    x = rng.normal(size=500)
    perfect = pd.DataFrame({"a": x, "b": x, "c": x})
    independent = pd.DataFrame(rng.normal(size=(2000, 4)))
    assert cronbach_alpha(perfect) == pytest.approx(1.0)
    assert abs(cronbach_alpha(independent)) < 0.1


def test_reliability_table_on_simulated_scales():
    tbl = reliability_table(simulate_survey(300, seed=5))
    assert (tbl["alpha"] > 0.7).all()


# ---- association measures ---------------------------------------------------------
def test_cramers_v_perfect_and_null():
    perfect = pd.DataFrame([[50, 0], [0, 50]])
    assert cramers_v(perfect, bias_correct=False) == pytest.approx(1.0)
    null = pd.DataFrame([[25, 25], [25, 25]])
    assert cramers_v(null) == pytest.approx(0.0, abs=1e-9)


def test_association_detects_dependence_and_residual_signs():
    labels = np.repeat([0, 1], 100)
    other = pd.Series(np.r_[np.repeat("x", 90), np.repeat("y", 10), np.repeat("x", 20), np.repeat("y", 80)])
    res = association(labels, other)
    assert res["p_value"] < 1e-10 and res["cramers_v"] > 0.5
    assert res["adj_residuals"].loc[0, "x"] > 0 > res["adj_residuals"].loc[1, "x"]


def test_permutation_test_identical_and_independent_partitions():
    rng = np.random.default_rng(0)
    a = rng.integers(0, 3, 200)
    same = agreement_permutation_test(a, a, n_perm=200)
    assert same.loc["ARI", "observed"] == pytest.approx(1.0) and same.loc["ARI", "p_value"] < 0.02
    indep = agreement_permutation_test(a, rng.integers(0, 3, 200), n_perm=300)
    assert indep.loc["ARI", "p_value"] > 0.05


# ---- choosing k -----------------------------------------------------------------
@pytest.fixture(scope="module")
def blobs():
    X, y = make_blobs(n_samples=300, centers=3, cluster_std=0.8, random_state=2)
    return standardise(pd.DataFrame(X)).to_numpy(), y


def test_selection_methods_recover_three_blobs(blobs):
    X, _ = blobs
    idx = evaluate_k(X, range(2, 7), n_init=5)
    assert idx["silhouette"].idxmax() == 3
    _, chosen = gap_statistic(X, range(1, 7), n_refs=10, n_init=3)
    assert chosen == 3


def test_stability_is_high_at_true_k_and_lower_when_over_split(blobs):
    X, _ = blobs
    s = summarise_stability(bootstrap_stability(X, [3, 7], n_boot=20))
    assert s.loc[3, "mean_ari"] > 0.95
    assert s.loc[7, "mean_ari"] < s.loc[3, "mean_ari"]


# ---- profiling ------------------------------------------------------------------
def test_anova_eta_squared_near_one_for_separated_groups():
    labels = np.repeat([0, 1], 50)
    scores = pd.DataFrame({"s": np.r_[np.zeros(50), np.ones(50) * 10] + np.random.default_rng(0).normal(0, 0.01, 100)})
    assert anova_table(scores, labels).loc["s", "eta_squared"] > 0.99


def test_name_segments_uses_highest_and_lowest_scales():
    prof = pd.DataFrame({"economy": [1.2, 0.0], "style": [-0.9, 0.1], "safety": [0.6, 0.0]}, index=[0, 1])
    names = name_segments(prof)
    assert names[0] == "High economy & safety, low style"
    assert names[1] == "Average on all scales"


def test_relabel_by_size_orders_largest_first():
    out = relabel_by_size([5, 5, 5, 2, 2, 9])
    assert list(out) == [0, 0, 0, 1, 1, 2]


# ---- end to end on simulated data ------------------------------------------------
def test_segments_carry_more_information_about_preference_than_demographics():
    from sklearn.cluster import KMeans

    df = simulate_survey(320, seed=11)
    z = standardise(scale_scores(df))
    df["segment"] = relabel_by_size(KMeans(4, n_init=20, random_state=0).fit_predict(z)).astype(str)
    out = predictive_value(df, "preferred_version",
                           {"demographics": ["gender", "age_group", "household", "income", "first_car"],
                            "segment": ["segment"]}, n_repeats=3)
    assert out.loc["segment", "log_loss"] < out.loc["demographics", "log_loss"]
    assert out.loc["segment", "log_loss"] < out.loc["none (class prior only)", "log_loss"]
