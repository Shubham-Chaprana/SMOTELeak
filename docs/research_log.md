# Research log

## Synthetic simulation reproduction

Retrospective record of experimental configurations, execution and validation.

* Established Python 3.13 virtual environment and pinned core scientific packages. Generated a 500:50 two-feature null dataset and visualized 450 SMOTE samples.
* Exploratory SVC used C=50, gamma=500, stratified split and decision scores; baseline AUC .4700, correct .4740, incorrect .8439 (reported terminal results). These are preliminary, not paper-aligned results.
* The source-aligned reproduction used C=500, gamma=50; adopted probability scores, unstratified split and source label ordering. Introduced explicit per-run seeds for reproducibility.
* Pilot: 40/40 successful comparisons, 48.05 seconds recorded; expected qualitative trend observed. Full run: 8,000 attempts, 7,900 successful, 100 recorded failures. No failed rows discarded from raw data.
* The full run used sequential execution followed by six-worker checkpoint recovery. Recovery of the remaining 700 records took 1099.51 seconds. Total elapsed time was not recorded precisely. Both 7,300-record checkpoints matched the final records.
* Compared author archive with full results; condition-level statistics and plots stored in comparison directory. Original archive failure positions match; exact original exception unknown. See reproduction report for numerical agreement and limitations.
* Three reproduction tests passed. A six-worker Linux pilot matched all 40 archived scores exactly; completed-checkpoint recovery was verified.

### Windows validation

* Unified multiprocessing runner successfully validated on Windows with Python 3.13 and Intel Core Ultra 5 125H.
* Complete checkpoint containing 8,000 records detected and preserved without rerunning experiments.
* Fresh six-worker pilot completed all 40 comparisons in 13.2746 seconds, compared with 48.0526 seconds for the original sequential pilot.
* Measured pilot speedup: 3.62x, corresponding to a 72.4% runtime reduction.
* Parallel and sequential pilot raw CSV records matched exactly.
* Original-paper comparison metrics recalculated successfully.
* Record validation confirmed 8,000 experimental records, zero duplicate experiment keys and zero seed mismatches.
* Three automated tests passed during the initial validation.

## Controlled extension

* Designed a fixed-test-set experiment with three pipelines,
matched original training observations and matched SMOTE counts.
* Initial seed-42 experiment produced AUC inflation of 0.2835.
* Exploratory 10-seed pilot produced mean inflation of 0.3867.
* Eleven automated tests passed.
* Implemented deterministic multiprocessing and checkpoint recovery.
* Formal pilot completed 50 comparisons across five imbalance ratios.
* Sequential pilot runtime: 68.4875 seconds.
* Eight-worker pilot runtime: 12.9395 seconds.
* Observed pilot speedup: 5.29x.
* Sequential and parallel pilot records matched exactly.
* Completed checkpoint recovery verified without recomputation.
* Full experiment completed 1500 comparisons in 723.2494 seconds.
* Positive inflation observed in 1165 of 1200 imbalanced runs.
* All 12 imbalanced conditions had individual 95% confidence
intervals entirely above zero.
* All 300 balanced sanity checks produced zero inflation.
* Generated statistical summaries and three figures in PNG and SVG.
* Raw-result validation recalculated statistical results
and confirmed exact pilot-to-full-run record equality.
* Pilot configuration was overwritten during checkpoint verification;
original execution timing is preserved in the report and research log.


## Real-world leakage benchmark

### Objective

Extend the controlled synthetic experiments to real-world
imbalanced classification datasets and evaluate variation
across classifiers and evaluation metrics.

### Dataset preparation

Acquired five UCI datasets:

- Blood Transfusion
- Ecoli
- Yeast
- Wine Quality (white wine subset)
- Page Blocks

The selected dataset populations contain 12,939 observations.

Converted classification targets to binary labels and recorded
dataset metadata, source references and SHA-256 checksums.

Retained identical feature vectors and grouped them during
original-data cross-validation to prevent exact feature
duplicates from crossing training and test partitions.

### Experimental design

Evaluated six classifiers:

- Logistic Regression
- Random Forest
- XGBoost
- SVM
- K-Nearest Neighbors
- Gaussian Naive Bayes

Implemented four experimental pipelines:

- Baseline without oversampling
- Correct training-only SMOTE
- Conventional incorrect SMOTE before cross-validation
- Controlled SMOTE contamination with matched original test
  observations and training class counts

Used 30 repetitions of five-fold cross-validation.

ROC-AUC was the primary metric and Average Precision was the
secondary metric.

No dataset-specific hyperparameter optimization was performed.

### Validation

All 37 automated tests passed.

Validated all 750 original grouped cross-validation folds.

Executed sequential and parallel pilots containing 600 model
fits each.

Sequential and parallel results matched exactly.

Verified completed checkpoint recovery.

### Full benchmark

Execution environment:

- Operating system: Windows
- Processor: Intel Core Ultra 5 125H
- Parallel workers: 8
- Multiprocessing context: spawn

Execution command:

    python src/real_world_experiment.py --repetitions 30 --workers 8 --output results/real_world/full

Execution results:

| Parameter | Value |
|---|---:|
| Completed tasks | 150/150 |
| Outer model fits | 18,000 |
| Dataset-classifier-pipeline combinations | 120 |
| Records per combination | 150 |
| Elapsed seconds | 624.749939 |
| Missing result records | 0 |

Runner SHA-256:

    be4d858e92d9e9054e79b793331253ee21f326c8db0498cf6db25f55e175583b

The first repetition of the full benchmark matched the pilot
results exactly.

All result completeness, uniqueness, metric range and matched
pipeline metadata checks passed.

### Statistical analysis

Generated repetition-level summaries, pipeline-level summaries,
paired differences and descriptive comparison statistics.

Generated seven figures in PNG and SVG formats.

Used repetition-level differences rather than treating
individual cross-validation folds as independent observations.

No independence-based significance tests were performed.

### Main findings

| Comparison | Mean ROC-AUC difference | Mean AP difference |
|---|---:|---:|
| Controlled SMOTE vs correct SMOTE | 0.035626 | 0.078934 |
| Correct SMOTE vs baseline | 0.004551 | -0.017810 |
| Incorrect SMOTE vs correct SMOTE | 0.059260 | 0.345311 |

Controlled ROC-AUC differences were positive in 28 of 30
dataset-classifier combinations.

Controlled AP differences were positive in 29 of 30
dataset-classifier combinations.

Positive repetition-level differences:

- ROC-AUC: 848/900
- Average Precision: 800/900

K-Nearest Neighbors exhibited the largest mean controlled
ROC-AUC difference.

Random Forest exhibited the largest mean controlled AP
difference.

Yeast exhibited the largest dataset-level mean differences
for both metrics.

Correctly applied SMOTE reduced mean AP in 24 of 30
dataset-classifier combinations.

Conventional incorrect pipeline differences are interpreted
as apparent performance differences because the evaluation
population and partitioning protocol are altered.

## Reproducibility validation

Date: 2026-12-15

- Added checksum-verified conversion of original simulation results.
- Recovered all 8,000 original simulation records.
- Preserved all 15 previously reported agreement statistics.
- Added five automated tests for original results processing.
- Handled undefined correlations explicitly.
- Added automatic PNG and SVG comparison figure generation.
- Created a separate clean Python 3.13 virtual environment.
- Successfully installed all pinned dependencies.
- Dependency validation reported no broken requirements.
- All 42 tests passed without warnings in 114.20 seconds.
- Recorded certifi 2026.11.20 as an additional dependency pin.

The experimental runners, raw experimental results, datasets,
model configurations and statistical methodology remain unchanged.

Full model training was not repeated during this validation.

### Analysis portability

The controlled and real-world analysis utilities reproduced the archived statistics using copies of the raw results in separate directories. This validation did not repeat model training.

## Supplementary experimental validation

The auxiliary control and conventional stratified resampling comparison were evaluated across 1,500 trials. Original controlled scores matched exactly. The article-stated SVC configuration was evaluated across 2,000 matched reproduction trials. Four supplementary tests passed on Windows; three sensitivity trials matched sequential and parallel execution exactly. Supplementary statistics and methodological constraints are recorded in [supplementary analysis](supplementary_analysis.md).
