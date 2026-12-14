# Datasets

The real-world experiments use three datasets from the UCI Machine Learning Repository.

## Sources

| Dataset | DOI | Positive class | License |
|---|---|---|---|
| Blood Transfusion Service Center | https://doi.org/10.24432/C5GS39 | 1 | CC BY 4.0 |
| Ecoli | https://doi.org/10.24432/C5388M | imU | CC BY 4.0 |
| Yeast | https://doi.org/10.24432/C5KG68 | ME2 | CC BY 4.0 |

Original dataset creators:

- Blood Transfusion: I-Cheng Yeh
- Ecoli: Kenta Nakai
- Yeast: Kenta Nakai

License: https://creativecommons.org/licenses/by/4.0/

## Acquisition

Datasets are retrieved using `tools/download_datasets.py` and the `ucimlrepo` package.

To reproduce dataset acquisition, run:

    python tools/download_datasets.py

The downloaded features are converted to numeric values and the original targets are converted to binary labels using the positive classes specified above. All remaining classes are assigned label 0.

No observations are removed during acquisition.

The generated CSV files are therefore derived versions of the original UCI datasets.

## Dataset characteristics

| Dataset | Samples | Features | Positives | Negatives | Imbalance ratio |
|---|---:|---:|---:|---:|---:|
| Blood Transfusion | 748 | 4 | 178 | 570 | 3.20 |
| Ecoli | 336 | 7 | 35 | 301 | 8.60 |
| Yeast | 1484 | 8 | 51 | 1433 | 28.10 |

The imbalance ratio is calculated as the number of negative samples divided by the number of positive samples.

## Data quality

| Dataset | Missing values | Duplicate rows | Duplicate feature rows | Constant features |
|---|---:|---:|---:|---:|
| Blood Transfusion | 0 | 215 | 246 | 0 |
| Ecoli | 0 | 0 | 0 | 0 |
| Yeast | 0 | 31 | 31 | 0 |

Duplicate counts exclude the first occurrence of each unique row or feature vector.

Dataset metadata, original class distributions and SHA-256 checksums are recorded in `raw/metadata.json`.

## Duplicate handling

Identical original feature vectors are assigned to the same group for group-aware cross-validation in the baseline, correct and controlled pipelines.

This prevents identical original feature vectors from appearing across training and test partitions without removing observations or resolving conflicting labels arbitrarily.

Identical feature vectors do not necessarily represent repeated measurements of the same individual.

The conventional incorrect pipeline uses ordinary stratified cross-validation after oversampling. Its results are reported separately because its splitting protocol and evaluation population differ.

## Validation

Five-fold grouped stratification was validated across ten repetitions for each dataset.

All 150 folds satisfied the following requirements:

- No overlap between training and test feature groups.
- Both classes present in the training and test partitions.
- At least six training observations per class to support SMOTE with five nearest neighbours.

All original observations are retained.