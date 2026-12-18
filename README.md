# SMOTELeak

Reproduction and controlled evaluation of SMOTE-induced data leakage in machine learning.

Applying synthetic oversampling before data partitioning can introduce information from held-out observations into the training process and inflate estimated model performance.

SMOTELeak investigates this bias through an independent reproduction of a published simulation, controlled synthetic experiments and a real-world benchmark.

## Evaluation pipelines

| Pipeline | Oversampling procedure | Test population |
|---|---|---|
| Baseline | No oversampling | Original held-out data |
| Correct | SMOTE on training data only | Original held-out data |
| Controlled | Synthetic training samples generated using the complete dataset | Same original held-out data |
| Incorrect | SMOTE before partitioning | Resampled data |

The controlled pipeline excludes original test observations from training while allowing them to influence synthetic sample generation. Training-set sizes and class distributions are matched with the correct pipeline.

This separates synthetic training contamination from changes in the test population.

## Results

### 1. Original simulation reproduction

Independent reproduction of the synthetic simulation from [Demircioğlu (2024)](https://doi.org/10.1038/s41598-024-62585-z).

The experiment covers four majority class sizes, twenty minority-to-majority ratios and 100 repetitions per condition. Of 8,000 attempted comparisons, 7,900 completed successfully.

| Metric | Original | Reproduced | Condition-level MAE |
|---|---:|---:|---:|
| Correct ROC-AUC | 0.501790 | 0.499123 | 0.008799 |
| Incorrect ROC-AUC | 0.642610 | 0.641785 | 0.006828 |
| Apparent inflation | 0.140820 | 0.142663 | 0.009828 |

![Original and reproduced simulation results](results/reproduction/comparison/comparison.png)

The condition-level correlation between original and reproduced inflation is 0.9894 across 79 valid conditions.

The reproduction recovers the original empirical pattern without claiming exact numerical replication.

[Reproduction report](docs/reproduction_report.md)

### 2. Controlled synthetic experiment

The controlled experiment uses identical original test observations and matched training-set sizes across three majority class sizes, five minority-to-majority ratios and 100 repetitions per condition.

![Controlled synthetic leakage](results/controlled/full/controlled_inflation.png)

- 1,500 experimental comparisons.
- Positive ROC-AUC inflation in 1,165 of 1,200 imbalanced comparisons (97.08%).
- Mean inflation between 0.2911 and 0.3271 at a minority-to-majority ratio of 10%.
- Identical pipeline scores in all 300 balanced sanity-check comparisons.

[Controlled experiment report](docs/controlled_experiment_report.md)

The independent auxiliary control yields positive contaminated-minus-auxiliary differences in 1,168 of 1,200 imbalanced trials. The article-stated SVC configuration also preserves positive mean inflation in all 16 evaluated imbalanced conditions. See the [supplementary analysis](docs/supplementary_analysis.md).

### 3. Real-world benchmark

Five binary classification datasets from the UCI Machine Learning Repository:

| Dataset | Samples | Features | Negative-to-positive ratio |
|---|---:|---:|---:|
| Blood Transfusion | 748 | 4 | 3.20 |
| Ecoli | 336 | 7 | 8.60 |
| Yeast | 1,484 | 8 | 28.10 |
| Wine Quality (white) | 4,898 | 11 | 3.62 |
| Page Blocks | 5,473 | 10 | 8.77 |

Classifiers: logistic regression, random forest, XGBoost, SVM, K-nearest neighbors and Gaussian naive Bayes.

The benchmark comprises 30 repetitions of five-fold cross-validation across four pipelines, producing 18,000 model fits.

The baseline, correct and controlled pipelines share group-aware folds and training-only feature scaling. Identical original feature vectors are assigned to the same group.

#### Controlled leakage results

![Controlled ROC-AUC differences](results/real_world/full/controlled_vs_correct_roc_auc.png)

![Controlled average precision differences](results/real_world/full/controlled_vs_correct_average_precision.png)

| Metric | Mean controlled difference | Positive dataset-model combinations |
|---|---:|---:|
| ROC-AUC | +0.035626 | 28/30 |
| Average precision | +0.078934 | 29/30 |

The largest mean differences were +0.163075 ROC-AUC for KNN on Yeast and +0.418566 average precision for random forest on Yeast.

Inflation varies across datasets and classifiers. Correctly applied SMOTE does not consistently improve performance over the baseline.

[Real-world experiment report](docs/real_world_experiment_report.md)

## Reproducibility

Experiments were executed using Python 3.13 on an Intel Core Ultra 5 125H CPU. Dependencies are pinned in `requirements.txt`.

### Installation

```bash
git clone https://github.com/Shubham-Chaprana/SMOTELeak.git
cd SMOTELeak
python -m venv .venv
```

Activate the environment on Windows:

```powershell
.\.venv\Scripts\Activate.ps1
```

On Linux or macOS:

```bash
source .venv/bin/activate
```

Install dependencies and run tests:

```bash
python -m pip install -r requirements.txt
python -m pip check
python -m pytest -q
```

The complete suite contains 46 tests covering experimental pipelines, dataset integrity, partition validation, deterministic execution, checkpoint handling and original results conversion.

### Regenerate analysis

Raw experimental results are included. Model training is not required to regenerate the main analyses.

```bash
python tools/compare_results.py
python tools/analyze_controlled.py
python tools/analyze_real_world.py
python tools/analyze_revision.py
```

For full experimental runs, dataset acquisition, source verification, execution parameters and checkpoint recovery, see the [reproducibility guide](docs/REPRODUCIBILITY.md).

## Limitations

- The reproduction covers the original synthetic simulation, not the complete radiomics study.
- The controlled experiments evaluate a specific contamination procedure. Individual parent observations of synthetic samples are not tracked.
- The real-world benchmark uses five selected datasets and fixed classifier configurations.
- Repeated cross-validation results are dependent. Real-world differences are summarized descriptively.
- The conventional incorrect pipeline changes both the splitting procedure and test population. Its scores are not directly comparable to the matched pipelines. Average precision is also sensitive to class prevalence.
- Duplicate feature grouping does not guarantee separation of all observations originating from the same underlying entity.

The study is an independent reproduction and exploratory empirical extension.

## Documentation

- [Reproducibility guide](docs/REPRODUCIBILITY.md)
- [Research log](docs/research_log.md)
- [Dataset provenance and licensing](data/README.md)
- [Original simulation results provenance](results/reproduction/comparison/README.md)

## References

1. Demircioğlu, A. (2024). Applying oversampling before cross-validation will lead to high bias in radiomics. Scientific Reports. https://doi.org/10.1038/s41598-024-62585-z
2. Demircioğlu, A. (2024). ResamplingBias, Revision1. Zenodo. https://doi.org/10.5281/zenodo.10890212
3. Vandewiele, G., et al. (2021). Overly optimistic prediction results on imbalanced data: a case study of flaws and benefits when applying over-sampling. Artificial Intelligence in Medicine. https://doi.org/10.1016/j.artmed.2020.101987

Individual UCI dataset citations are provided in the dataset documentation.

## License and citation

The original SMOTELeak software is distributed under the [MIT License](LICENSE).

Third-party datasets and converted original simulation results retain their respective CC BY 4.0 licenses. Attribution and modification details are provided in their provenance documentation.

Cite the archived research artifact:

Chaprana, S. (2026). *SMOTELeak: Reproduction and Controlled Evaluation of SMOTE-Induced Data Leakage*, version 1.0.0. Zenodo. https://doi.org/10.5281/zenodo.25376568.

Citation metadata is available in [CITATION.cff](CITATION.cff).
