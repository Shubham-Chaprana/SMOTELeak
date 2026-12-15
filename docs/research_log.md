# Research log  -  Sprint 1

Retrospective log compiled from development notes, saved scripts and experimental results.

* Established Python 3.13 virtual environment and pinned core scientific packages. Generated a 500:50 two-feature null dataset and visualized 450 SMOTE samples.
* Exploratory SVC used C=50, gamma=500, stratified split and decision scores; baseline AUC .4700, correct .4740, incorrect .8439 (reported terminal results). These are preliminary, not paper-aligned results.
* Inspected author source: corrected hyperparameters to C=500, gamma=50; adopted probability scores, unstratified split and source label ordering. Introduced explicit per-run seeds for reproducibility.
* Pilot: 40/40 successful comparisons, 48.05 seconds recorded; expected qualitative trend observed. Full run: 8,000 attempts, 7,900 successful, 100 recorded failures. No failed rows discarded from raw data.
* Sequential execution was inefficient. Stopped after 7,300 saved rows and resumed with six processes; recovery took 1099.51 seconds (18m 20s). Total runtime not precisely logged. Both backups matched all corresponding final records. Future experiments use small sequential and parallel pilots before full launch.
* Compared author archive with full results; condition-level statistics and plots stored in comparison directory. Original archive failure positions match; exact original exception unknown. See reproduction report for numerical agreement and limitations.
* Refactored into unified runner; three tests passed, fresh six-worker pilot matched all 40 archived scores exactly in Linux, complete checkpoint preserved. Windows smoke test subsequently passed; see Final Windows validation below. No full rerun required on current evidence.

### Final Windows validation

* Unified multiprocessing runner successfully validated on Windows with Python 3.13 and Intel Core Ultra 5 125H.
* Complete checkpoint containing 8,000 records detected and preserved without rerunning experiments.
* Fresh six-worker pilot completed all 40 comparisons in 13.2746 seconds, compared with 48.0526 seconds for the original sequential pilot.
* Measured pilot speedup: 3.62x, corresponding to a 72.4% runtime reduction.
* Parallel and sequential pilot raw CSV records matched exactly.
* Original-paper comparison metrics recalculated successfully.
* Final repository audit confirmed 8,000 experimental records, zero duplicate experiment keys and zero seed mismatches.
* Three automated tests passed during the sandbox pre-commit audit.

## Sprint 2 - Controlled extension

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
* All 300 balanced negative controls produced zero inflation.
* Generated statistical summaries and three figures in PNG and SVG.
* Independent repository audit recalculated statistical results
and confirmed exact pilot-to-full-run record equality.
* Pilot configuration was overwritten during checkpoint verification;
original execution timing is preserved in the report and research log.
* Further synthetic experiments deferred to avoid scope expansion.

## Sprint 3: Real-world leakage benchmark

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

### Implementation

Created or updated:

- tools/download_datasets.py
- data/README.md
- data/raw/metadata.json
- src/real_world_experiment.py
- tests/test_real_world_experiment.py
- tools/analyze_real_world.py
- docs/real_world_experiment_report.md

Implemented deterministic seed generation, parallel execution,
checkpoint recovery and configuration validation.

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

### Outcome

Completed the real-world extension with five datasets, six
classifiers, four experimental pipelines and 18,000 outer
model fits.

The full experimental methodology, results, figures and
limitations are documented in real_world_experiment_report.md.

Further experimental expansion is not planned for the current
benchmark scope.

The next sprint focuses on repository auditing, documentation,
publication preparation and technical communication.

## Sprint 4: Reproducibility validation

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

### Reproducibility documentation and analysis portability

Added a root README and a dedicated reproducibility guide
covering environment setup, experimental execution,
checkpoint recovery and expected results.

Added optional input directory arguments to the controlled
and real-world analysis utilities.

Both utilities were validated using copies of the archived
raw results in separate directories. All validation checks
passed and the reported numerical findings remained unchanged.

No experimental or statistical methodology was modified.