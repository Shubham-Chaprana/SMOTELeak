# Controlled Extension: Performance Inflation on Fixed Test Sets

## Research objective

Investigate whether performance inflation caused by contaminated
SMOTE training data persists when evaluation uses identical,
original held-out observations and matched training class counts.

## Methodology

Three pipelines were evaluated:

1. Baseline without oversampling.
2. Correct SMOTE applied exclusively to training observations.
3. Contaminated SMOTE generated using the complete original dataset,
   with only synthetic observations transferred into training.

All pipelines shared the same original training and test observations.
Both SMOTE pipelines had identical training class counts.

The experiment retained the source-aligned SVM configuration from
the original reproduction and introduced stratified holdout splitting.

## Experimental configuration

- Majority class sizes: 250, 500, 1000.
- Minority-to-majority ratios: 10%, 25%, 50%, 75%, 100%.
- Repetitions per condition: 100.
- Total conditions: 15.
- Total comparisons: 1500.
- Evaluation metric: ROC-AUC.
- Deterministic per-repetition random seeds.
- Eight-worker multiprocessing with checkpoint recovery.
- Paired 95% Student-t confidence intervals.

## Results

All 1500 comparisons completed successfully.

Among 1200 imbalanced comparisons, 1165 (97.08%) exhibited
positive ROC-AUC inflation.

All 12 imbalanced conditions had individual 95% confidence
intervals for mean paired inflation entirely above zero.

At a 10% minority-to-majority ratio, mean inflation ranged
from 0.291060 to 0.327074 across dataset sizes.

For 1000 majority observations at this ratio:

- Baseline ROC-AUC: 0.496317.
- Correct SMOTE ROC-AUC: 0.499800.
- Contaminated SMOTE ROC-AUC: 0.826874.
- Mean paired inflation: 0.327074.
- 95% confidence interval: [0.314913, 0.339235].

Mean inflation decreased as class balance increased.

All 300 balanced sanity-check comparisons produced identical
scores across the three pipelines and zero inflation.

## Interpretation

The results demonstrate that substantial apparent predictive
performance can arise from contaminated synthetic training data,
even when evaluation is restricted to unchanged original test
observations.

Matching original training observations, test observations and
training class counts removes important confounding differences
present in the original incorrect-resampling experiment.

## Computational validation

- Eleven automated tests passed.
- All 1500 experimental records passed integrity checks.
- Zero duplicate experimental keys.
- Zero deterministic seed mismatches.
- Sequential pilot runtime: 68.4875 seconds.
- Eight-worker pilot runtime: 12.9395 seconds.
- Observed pilot speedup: approximately 5.29x.
- Full experiment runtime: 723.2494 seconds.

## Limitations

- Synthetic data contains two uniformly distributed features
  with no genuine predictive signal.
- Only one SVM configuration was evaluated.
- Individual SMOTE parent observations were not traced.
- Matching training counts does not imply identical synthetic
  training distributions.
- Confidence intervals are condition-specific and unadjusted
  for multiple comparisons.
- Pilot timing comparisons are not controlled hardware benchmarks.
- Differences from the original reproduction cannot be directly interpreted as
  the isolated contribution of test-set alteration.

The subsequent [real-world benchmark](real_world_experiment_report.md) extends this evaluation to five datasets and six classifiers.

## Reproducibility

Experimental implementation:
src/controlled_experiment.py

Automated tests:
tests/test_controlled_experiment.py

Statistical analysis:
tools/analyze_controlled.py

Raw results, configuration, statistical summaries and figures:
results/controlled/full/

### Additional computational validation

- All 50 sequential and parallel pilot records matched exactly.
- Completed checkpoint recovery was successfully verified.
- No experimental records were recomputed during checkpoint recovery.

The [supplementary analysis](supplementary_analysis.md) evaluates an independent auxiliary generation pool and conventional stratified resampling on the same 1,500 trials.
