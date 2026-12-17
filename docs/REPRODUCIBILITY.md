# Reproducibility guide

This guide describes how to verify the implementation,
regenerate the archived analyses and repeat the experiments.

All commands should be executed from the repository root.

## 1. Environment setup

Python 3.13 is the reference Python version.

Create a virtual environment using Python 3.13:

```bash
python -m venv .venv
```

On Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

On Linux or macOS:

```bash
source .venv/bin/activate
```

Verify the Python version:

```bash
python --version
```

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

The experiments require no GPU, external API keys or paid services.

## 2. Installation verification

```bash
python -m pip check
python -m pytest -q
```

Expected results:

- No broken requirements found.
- 46 collected tests.

The original 42-test suite was validated in a separate clean
Python 3.13 environment on Windows.

The recorded execution time was 114.20 seconds.

## 3. Regenerate existing analyses

The repository includes raw experimental results, derived
datasets and converted original simulation results.

No model training or dataset downloads are required for
this stage.

```bash
python tools/compare_results.py
python tools/analyze_controlled.py
python tools/analyze_real_world.py
python tools/analyze_revision.py
```

These commands regenerate the statistical summaries and
figures in their respective archived results directories.

### Expected comparison statistics

| Metric | MAE | RMSE |
|---|---:|---:|
| Correct ROC-AUC | 0.008799 | 0.012559 |
| Incorrect ROC-AUC | 0.006828 | 0.009212 |
| Apparent inflation | 0.009828 | 0.013877 |

The condition-level correlation for apparent inflation
should be approximately 0.989421.

### Expected controlled synthetic results

- 1,500 comparisons.
- 15 experimental conditions.
- 1,165 positive inflation results among 1,200 imbalanced comparisons.
- 300 balanced negative controls with identical pipeline scores.
- Positive inflation percentage of 97.08% among imbalanced comparisons.

### Expected real-world results

- 18,000 raw result records.
- 120 dataset-model-pipeline combinations.
- 3,600 repetition-level summaries.
- 5,400 repetition-level difference records.
- 180 statistical summary records.

| Metric | Mean controlled difference |
|---|---:|
| ROC-AUC | 0.035626 |
| Average precision | 0.078934 |

Small floating-point differences may occur across software
versions and computing platforms.

## 4. Independently verify original simulation results

This step is optional because the converted original
results are already included in the repository.

Download the Revision1 archive from:

https://doi.org/10.5281/zenodo.10890212

The expected SHA-256 checksum of the serialized
`simulation/results.dump` file is:

```text
0d3901241547a2707fa4b085a54e4ab51941ac93802022c5cfbf2e60ec578fa2
```

Convert the original results:

```bash
python tools/prepare_original_results.py PATH_TO_ARCHIVE
```

Replace `PATH_TO_ARCHIVE` with the path to the downloaded
ZIP archive. Quote paths containing spaces.

Expected output: 8,000 converted records.

The converter verifies the source checksum before
deserialization and is intended only for the supported
original results file.

Regenerate the comparison:

```bash
python tools/compare_results.py
```

See [original results provenance](../results/reproduction/comparison/README.md)
for attribution and licensing details.

## 5. Dataset acquisition

The derived datasets used in the experiments are included
under `data/raw/`.

Independent acquisition is optional.

```bash
python tools/download_datasets.py
```

This requires internet access to the UCI Machine Learning
Repository.

Dataset acquisition may overwrite existing derived data
files. Preserve the archived data before running this
command if exact historical comparisons are required.

Dataset definitions, processing steps, attribution and
checksums are documented in [data/README.md](../data/README.md).

## 6. Repeat the experiments

Use separate output directories for new experiments to
avoid overwriting the archived results.

The commands below use a directory named `reruns/`.

The analysis utilities expect complete experimental results
rather than pilot results.

### 6.1 Paper reproduction

Run the small pilot first:

```bash
python src/reproduce_paper.py --pilot --workers 6 --output reruns/reproduction/pilot
```

Expected: 40 attempted comparisons.

Run the full experiment:

```bash
python src/reproduce_paper.py --workers 6 --output reruns/reproduction/full
```

Experimental configuration:

- Majority class sizes: 100, 250, 500, 1000.
- Minority-to-majority ratios: 5% to 100% in steps of 5%.
- Repetitions: 100 per condition.
- Total attempted comparisons: 8,000.
- Expected successful comparisons: 7,900.
- Expected failed comparisons: 100.

The expected reproduction failures occur at majority size
100 and minority-to-majority ratio 5%, where insufficient
minority observations are available for SMOTE.

Expected output files:

- `raw.csv`
- `summary.csv`
- `config.json`
- `simulation.png`

Compare the new results against the original simulation:

```bash
python tools/compare_results.py --reproduced reruns/reproduction/full/raw.csv --output reruns/reproduction/comparison
```

The comparison statistics and figures are saved under
`reruns/reproduction/comparison/`.

See [reproduction report](reproduction_report.md).

### 6.2 Controlled synthetic experiments

Run the pilot:

```bash
python src/controlled_experiment.py --pilot --workers 8 --output reruns/controlled/pilot
```

Expected: 50 comparisons.

Run the full experiment:

```bash
python src/controlled_experiment.py --workers 8 --output reruns/controlled/full
```

Experimental configuration:

- Majority class sizes: 250, 500, 1000.
- Minority-to-majority ratios: 10%, 25%, 50%, 75%, 100%.
- Repetitions: 100 per condition.
- Base seed: 2026.
- Total comparisons: 1,500.
- Total outer model fits: 4,500.

Expected primary output files:

- `raw.csv`
- `summary.csv`
- `config.json`

Analyze the newly generated full experimental results:

```bash
python tools/analyze_controlled.py --input reruns/controlled/full
```

The statistical summary and figures are saved in the
same directory.

Generated analysis files:

- `statistical_summary.csv`
- `controlled_inflation.png`
- `controlled_inflation.svg`
- `controlled_pipeline_comparison.png`
- `controlled_pipeline_comparison.svg`
- `controlled_inflation_distribution.png`
- `controlled_inflation_distribution.svg`

See [controlled experiment report](controlled_experiment_report.md).

### 6.3 Real-world benchmark

Run a small pilot:

```bash
python src/real_world_experiment.py --repetitions 1 --workers 8 --output reruns/real_world/pilot
```

Expected: 600 model fits.

Run the full benchmark:

```bash
python src/real_world_experiment.py --repetitions 30 --workers 8 --output reruns/real_world/full
```

Experimental configuration:

- Five datasets.
- Six classifiers.
- Four evaluation pipelines.
- Five folds.
- Thirty repetitions.
- Base seed: 2026.
- Total model fits: 18,000.

Expected primary output files:

- `raw.csv`
- `config.json`

Analyze the newly generated full experimental results:

```bash
python tools/analyze_real_world.py --input reruns/real_world/full
```

The repetition summaries, difference statistics and
figures are saved in the same directory.

Generated statistical files:

- `repetition_summary.csv`
- `pipeline_summary.csv`
- `paired_differences.csv`
- `statistical_summary.csv`

Generated figures, each available in PNG and SVG formats:

- `controlled_vs_correct_roc_auc`
- `controlled_vs_correct_average_precision`
- `correct_vs_baseline_roc_auc`
- `correct_vs_baseline_average_precision`
- `controlled_distribution_roc_auc`
- `controlled_distribution_average_precision`
- `pipeline_comparison`

See [real-world experiment report](real_world_experiment_report.md).

## 7. Parallel execution

The experimental runners support configurable worker counts.

Use `--workers 1` for sequential execution.

Higher worker counts may reduce execution time but increase
CPU and memory usage.

The final controlled and real-world experiments used eight
workers on an Intel Core Ultra 5 125H processor.

Sequential and parallel pilot results were compared during
development and produced identical experimental records
in the tested environment.

## 8. Checkpoint recovery

The reproduction, controlled and real-world runners preserve completed experimental
records in checkpoint files. Supplementary runners do not support automatic resume.

To resume an interrupted experiment, repeat the original
command using the same output directory and experimental
configuration.

Do not mix checkpoints from different experimental
configurations or manually modify checkpoint records.

The real-world runner also validates dataset checksums
and its recorded script checksum when resuming.

Use a new output directory when changing the experiment
configuration.

A completed checkpoint may cause the runner to skip model
training. Use an empty output directory when starting an
independent full rerun.

## 9. Reference execution times

Hardware: Intel Core Ultra 5 125H, Windows.

| Experiment | Workers | Recorded time |
|---|---:|---:|
| Reproduction pilot | 6 | 13.27 seconds |
| Controlled synthetic full run | 8 | 723.25 seconds |
| Real-world full run | 8 | 624.75 seconds |
| Original 42-test suite | Not applicable | 114.20 seconds |

The full paper reproduction was completed across multiple
execution sessions, including sequential execution and
parallel checkpoint recovery.

Its recorded runtime should not be interpreted as the
runtime of a single uninterrupted parallel execution.

Actual execution times depend on hardware, software
versions and available system resources.

## 10. Analysis portability

The controlled and real-world analysis utilities accept
an optional `--input` argument specifying the directory
containing full experimental results.

Without this argument, the utilities analyze the
corresponding archived results directory.

The custom-directory functionality was validated using
copies of the archived raw results and the required
real-world configuration file.

Both analyses completed successfully, with all validation
checks passing and the reported numerical findings unchanged.

This validation confirms analysis portability rather than
an independent repetition of model training.

The `reruns/` directory is excluded from version control
to avoid committing redundant experimental outputs.

## 11. Reproducibility boundaries

The archived results, experimental configurations, seeds,
dataset checksums and analysis utilities are provided.

The original paper reproduction uses independent random
samples and newer dependency versions than the original
study. Exact numerical replication of the author's
results is not expected.

The original 42-test suite was validated in a fresh Windows environment. Four supplementary tests subsequently passed on Windows. Full experimental training was not repeated during the clean-environment validation.

Cross-platform bitwise equality is not guaranteed.

For methodological details and limitations, consult the
individual experiment reports and the research log.

## 12. Supplementary experiments

Use empty output directories for these runners; automatic resume is not supported.

```bash
python src/auxiliary_control.py --workers 8 --output reruns/auxiliary/full
python src/parameter_sensitivity.py --workers 8 --output reruns/parameter_sensitivity/full
python tools/analyze_revision.py
```

The supplementary analysis reads the archived full results. The auxiliary and sensitivity runners reference the archived controlled and reproduction results respectively.
