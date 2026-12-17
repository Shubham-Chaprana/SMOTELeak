# Supplementary experimental analysis

## Independent auxiliary control

The controlled synthetic experiment was extended with two additional pipelines. The auxiliary pipeline replaces held-out feature vectors in the SMOTE generation pool with independent uniform draws, retaining their labels and row positions. Synthetic rows are sampled without replacement to match the training-only SMOTE count. Original training and evaluation observations remain fixed. The conventional pipeline applies SMOTE before a stratified holdout of the resampled population; its contrast with correct SMOTE is descriptive because test populations differ.

All 1,500 comparisons completed. The three original pipeline scores and associated metadata match the archived controlled records exactly. Across 12 imbalanced conditions, mean auxiliary-minus-correct differences range from -0.014960 to 0.007908. Two pointwise 95% intervals exclude zero, both negative. This is not an equivalence test. Mean contaminated-minus-auxiliary differences range from 0.038116 to 0.329015; all 12 pointwise intervals exclude zero and 1,168 of 1,200 paired differences are positive. The balanced conditions add no synthetic observations and serve as implementation sanity checks.

The auxiliary control matches generation pool size and label counts, not realized feature geometry. The results support held-out contamination rather than pool size alone as an explanation for inflation in this null-signal setting. Individual synthetic parentage is not tracked.

## SVC parameter sensitivity

The article-stated configuration (C=50, gamma=500) was evaluated on 2,000 source-aligned reproduction trials, spanning four majority sizes (100, 250, 500, 1000), five balance ratios (10, 25, 50, 75, 100 percent) and 100 repetitions. The archived-code configuration (C=500, gamma=50) uses existing reproduction scores with matching dataset seeds and partitioning. All 2,000 comparisons completed. The article configuration yields positive mean inflation and pointwise 95% intervals above zero in all 16 imbalanced conditions. Mean inflation is larger than the archived configuration in 14 of 16 conditions, with reversals at N=1000 and balance 10 and 25 percent. Both parameters change together; individual parameter effects are not isolated.

## Monte Carlo agreement

For each valid reproduction condition and metric, the difference between independent sample means is divided by the combined estimated standard error, sqrt(s_original^2/n_original + s_reproduced^2/n_reproduced). For each of correct ROC-AUC, incorrect ROC-AUC and their within-run difference, 75 of 79 standardized differences have absolute magnitude at most 1.96. The calculation assumes independent repetitions as a descriptive approximation; original random-stream independence is not established. No equivalence margin or formal equivalence test is used.

## Real-world variability

Fold scores are averaged within each repetition. Absolute performance is summarized across the 30 repetitions using means, standard deviations and medians. Paired differences additionally include the first and third quartiles. Repeated folds and repetitions share observations; these summaries describe variation rather than independent population-level uncertainty.

## Reproduction

Run `python tools/analyze_revision.py` from the repository root. The script validates raw result keys, score ranges, matched seeds and auxiliary archive agreement, then writes supplementary CSV tables to `results/revision_analysis/`. Pointwise intervals use Student's t distribution without multiplicity adjustment.
