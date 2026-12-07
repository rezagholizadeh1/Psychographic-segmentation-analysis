# Psychographic Customer Segmentation

[![tests](https://github.com/rezagholizadeh1/psychographic-segmentation-analysis/actions/workflows/ci.yml/badge.svg)](https://github.com/rezagholizadeh1/psychographic-segmentation-analysis/actions)

A segmentation workflow that treats cluster analysis as **measurement and validation**, not just as running k-means. It builds reliable lifestyle scales, chooses the number of segments from several criteria, tests whether the solution is stable and algorithm-independent, and then asks the question managers care about: *do the segments tell us anything about preferences that demographics do not?*

![Segment profiles](figures/segment_profiles.png)

## Why this matters

Segmentation is only valuable if the segments are (1) real enough to be reproducible, (2) distinct enough to be described, and (3) *useful*, meaning they relate to something the firm can act on. Most applied segmentation stops at step 2. This project adds explicit checks for 1 and 3: bootstrap stability, agreement across algorithms, permutation tests, and a cross-validated comparison of segments against demographics as predictors of stated preference.

## What is in here

| Component | Description |
|---|---|
| `customer_segmentation/preprocessing.py` | Scale scores, Cronbach's alpha, item-total diagnostics, standardisation |
| `customer_segmentation/selection.py` | Elbow, silhouette, Calinski-Harabasz, Davies-Bouldin, gap statistic, bootstrap stability |
| `customer_segmentation/algorithms.py` | k-means, four hierarchical linkages and a Gaussian mixture, with partition agreement (ARI) |
| `customer_segmentation/profiling.py` | Segment profiles, ANOVA with eta-squared, automatic segment naming, chi-square with bias-corrected Cramér's V and adjusted residuals, permutation test of ARI/NMI, cross-validated predictive comparison |
| `customer_segmentation/simulate.py` | Generator for the synthetic survey (known planted segments) |
| `notebooks/01_segmentation_analysis.ipynb` | End-to-end walkthrough, with outputs |
| `tests/` | 13 unit tests (alpha, Cramér's V, permutation test, k recovery on blobs, stability, segment naming, end-to-end check) |
| `data/sample_survey.csv` | **Synthetic** survey of 320 respondents |

## Method in brief

1. **Measure.** 24 seven-point agreement items form six lifestyle scales (economy, practicality, style, performance, safety, status); reliability is checked before items are averaged.
2. **Choose k.** Silhouette, gap statistic, bootstrap stability and managerial interpretability are read together, because each alone can mislead.
3. **Test robustness.** The same data are clustered with six algorithms; agreement is measured with the adjusted Rand index (ARI).
4. **Profile.** Segment means on the clustering scales, ANOVA effect sizes, automatic descriptive names.
5. **Validate on external variables.** Because segments are built from the lifestyle scales, differences on those scales are guaranteed. The informative tests use variables *not* used for clustering: demographics and stated preference between three concept versions.
6. **Check against truth.** Because the data are simulated, the recovered segments can be compared with the planted ones.

## Results on the synthetic sample

*Illustrative only: the data are simulated, so these numbers describe the method, not a market.*

* **Reliability.** All six scales have alpha between 0.82 and 0.88.
* **Number of segments.** The silhouette prefers 2 (a coarse "more vs. less of everything" split); the gap statistic picks **4**; bootstrap stability is 0.94 at k = 3, 0.88 at k = 4 and drops to 0.74 at k = 5. Four is chosen as a judgement across criteria.

![Choosing k](figures/k_selection.png)

* **Algorithms.** k-means, Ward, complete linkage and the mixture model agree moderately (ARI about 0.65 to 0.70). Single and average linkage chain: they isolate one or two respondents and lump everyone else together, and average linkage's high silhouette is an artefact of that.
* **Segments.** Economy and practicality (32%), safety (28%), style and status (22%), performance and status (18%).
* **Who they are.** Age group (Cramér's V about 0.20) and household type (0.23) are clearly related to segment, income weakly (0.12), gender and first-car status not at all.
* **What they want.** Segment and preferred version are strongly related (V = 0.33); agreement ARI 0.08 against about 0 under permutation (p < 0.001).

![Segment × preferred version](figures/preference_residuals.png)

* **Do segments beat demographics?** In repeated 5-fold cross-validation, demographics predict the preferred version no better than the overall shares (log loss 1.07), while the four segments reduce it to about 0.97 and raise accuracy from 41% to about 50%. Adding demographics on top of the segments does not help. The gain is moderate and the fold-to-fold error bars overlap, so it is suggestive rather than conclusive at this sample size.

![Predictive comparison](figures/predictive_value.png)

* **Recovery of the planted segments.** ARI 0.79 against the truth, with the few errors being respondents near the boundary between two segments.

## Quick start

```bash
git clone https://github.com/rezagholizadeh1/psychographic-segmentation-analysis.git
cd psychographic-segmentation-analysis
pip install -r requirements.txt
jupyter lab notebooks/01_segmentation_analysis.ipynb
pytest            # run the tests
```

### Use it on your own survey

Provide a CSV with the lifestyle items named `<scale>_<number>` (the notebook shows the layout), or build your own scale scores and skip the first step:

```python
import pandas as pd
from sklearn.cluster import KMeans
from customer_segmentation import (scale_scores, standardise, evaluate_k, gap_statistic,
                                   bootstrap_stability, summarise_stability, segment_profile,
                                   name_segments, relabel_by_size)

df = pd.read_csv("my_survey.csv")
Z = standardise(scale_scores(df))               # or your own matrix of standardised scores
print(evaluate_k(Z.to_numpy()))                 # internal indices for k = 2..8
gap, k_gap = gap_statistic(Z.to_numpy())        # gap statistic
print(summarise_stability(bootstrap_stability(Z.to_numpy())))
labels = relabel_by_size(KMeans(4, n_init=50, random_state=0).fit_predict(Z))
print(name_segments(segment_profile(Z, labels)))
```

## Limitations

* **Stated preference is not behaviour.** Real purchases also depend on price, availability and context.
* **Segments are a modelling choice.** Respondents form a continuum; clusters are useful partitions of it, and the stability and agreement checks show how far to trust them.
* **Ordinal data and Euclidean distance.** Averaged seven-point items are treated as interval-scaled, a standard approximation.
* **Sample size.** With a few hundred respondents, small segments and modest effects are estimated imprecisely.
* **The sample data are synthetic.**

## References

* Cronbach, L. J. (1951). Coefficient alpha and the internal structure of tests. *Psychometrika*, 16, 297-334.
* Hennig, C. (2007). Cluster-wise assessment of cluster stability. *Computational Statistics & Data Analysis*, 52(1), 258-271.
* Hubert, L., & Arabie, P. (1985). Comparing partitions. *Journal of Classification*, 2, 193-218.
* Tibshirani, R., Walther, G., & Hastie, T. (2001). Estimating the number of clusters in a data set via the gap statistic. *Journal of the Royal Statistical Society B*, 63(2), 411-423.
* Wedel, M., & Kamakura, W. A. (2000). *Market Segmentation: Conceptual and Methodological Foundations* (2nd ed.). Kluwer.

## License

MIT. See `LICENSE`.
