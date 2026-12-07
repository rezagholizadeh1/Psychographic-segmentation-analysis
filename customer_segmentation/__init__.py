"""Psychographic customer segmentation: scales, clustering diagnostics, profiling and validation."""

from .algorithms import agreement_matrix, compare_algorithms, fit_all
from .preprocessing import cronbach_alpha, reliability_table, scale_scores, standardise
from .profiling import (agreement_permutation_test, anova_table, association, cramers_v, name_segments,
                        predictive_value, relabel_by_size, segment_profile)
from .selection import bootstrap_stability, evaluate_k, gap_statistic, summarise_stability
from .simulate import simulate_survey

__all__ = [
    "agreement_matrix", "agreement_permutation_test", "anova_table", "association", "bootstrap_stability",
    "compare_algorithms", "cramers_v", "cronbach_alpha", "evaluate_k", "fit_all", "gap_statistic", "name_segments",
    "predictive_value", "relabel_by_size", "reliability_table", "scale_scores", "segment_profile", "simulate_survey", "standardise",
    "summarise_stability",
]
