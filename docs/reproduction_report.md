# Original simulation reproduction

## Scope and reference

Demircioğlu, A. (2024). Applying oversampling before
cross-validation will lead to high bias in radiomics.
Scientific Reports.

- Article: https://doi.org/10.1038/s41598-024-62585-z
- Source code: https://github.com/aydindemircioglu/ResamplingBias
- Archived results: https://doi.org/10.5281/zenodo.10890212

This is an independent, source-aligned reproduction of
the synthetic simulation, not the entire radiomics study.

The original `simulation/results.dump` file was verified
against the Zenodo Revision1 archive using SHA-256.

## Method

- Two independent uniform(-1, 1) features.
- Identical class-conditional distributions.
- Majority class label: 1.
- Majority class sizes: 100, 250, 500, 1000.
- Minority-to-majority ratios: 5% to 100% in steps of 5%.
- Repetitions: 100 per condition.
- RBF SVC: C=500, gamma=50, probability=True, random_state=42.
- SMOTE: k_neighbors=5, random_state=42.
- Unstratified 80:20 holdout, random_state=42.
- Evaluation metric: probability-based ROC-AUC.

The correct pipeline splits the original data before
resampling the training set. The incorrect pipeline
resamples the complete dataset before splitting.

This experiment uses repeated holdout rather than
outer cross-validation.

The incorrect pipeline changes the test population
as well as permitting leakage. Its performance gap
therefore represents apparent inflation rather than
an isolated causal leakage effect.

## Results

Both the original and reproduced results contain 8,000
attempts, with 7,900 successful comparisons and 100
failures at N=100 and a minority-to-majority ratio of 5%.

The reproduced failures concern insufficient minority
neighbours for SMOTE. The original implementation
catches exceptions without recording their causes.

| Metric | Original | SMOTELeak | Condition-level MAE | RMSE |
|---|---:|---:|---:|---:|
| Correct ROC-AUC | 0.501790 | 0.499123 | 0.008799 | 0.012559 |
| Incorrect ROC-AUC | 0.642610 | 0.641785 | 0.006828 | 0.009212 |
| Apparent inflation | 0.140820 | 0.142663 | 0.009828 | 0.013877 |

Condition-level Pearson correlations:

- Correct ROC-AUC: -0.003645.
- Incorrect ROC-AUC: 0.995480.
- Apparent inflation: 0.989421.

The correlation for correct ROC-AUC is not informative
because both curves remain close to chance performance.

These are descriptive comparisons across 79 valid
conditions, not statistical equivalence tests.
Original and reproduced repetitions are not paired
by random seed.

At N=1000 and a minority-to-majority ratio of 5%,
the reproduced correct and incorrect mean ROC-AUC
values are 0.488993 and 0.828842, respectively.

Both experiments converge near chance performance
at a ratio of 100%.

![Original and reproduced simulation results](../results/reproduction/comparison/comparison.png)

## Implementation differences

The article specifies C=50 and gamma=500, whereas the archived implementation uses C=500 and gamma=50. Matched sensitivity results and Monte Carlo agreement statistics are reported in the [supplementary analysis](supplementary_analysis.md).

| Dependency | Original | SMOTELeak |
|---|---|---|
| NumPy | 1.24.3 | 2.3.5 |
| scikit-learn | 1.2.2 | 1.8.0 |
| imbalanced-learn | 0.10.1 | 0.14.1 |
| pandas | 2.0.2 | 2.2.3 |
| matplotlib | 3.7.1 | 3.10.8 |

The original implementation uses a global random
number generator and 30 loky workers.

SMOTELeak assigns an explicit seed to each repetition
using `SeedSequence([42, N, balance, repetition])`.

The full reproduction was initially executed
sequentially and subsequently completed using six
parallel workers with checkpoint recovery.

Independent random samples and dependency differences
may contribute to numerical discrepancies. Their
individual effects were not measured.

## Validation

- Experimental seeds and unique record keys verified.
- Both 7,300-record checkpoints matched the final records.
- Three reproduction tests passed during initial validation.
- Sequential and parallel pilot results matched exactly.
- Windows and Linux pilot execution validated.
- Completed checkpoint recovery validated.

The full reproduction was not repeated during the
final environment validation.

## Data provenance

The converted original simulation results retain
their CC BY 4.0 license.

Source verification, checksums, conversion details
and attribution are documented in the
[original results provenance](../results/reproduction/comparison/README.md).

## Conclusion

The numerical and qualitative agreement supports
successful independent reproduction of the original
synthetic simulation.

The agreement is condition-level; individual archived scores are not reproduced exactly.

The subsequent [controlled experiment](controlled_experiment_report.md)
holds original test observations fixed and matches
training counts to better isolate the effect of
contaminated synthetic training data.
