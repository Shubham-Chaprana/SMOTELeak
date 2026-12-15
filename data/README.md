# Datasets

The real-world benchmark uses five datasets from the UCI Machine Learning Repository.

## Sources

| Dataset | Creator(s) | DOI | Positive class |
|---|---|---|---|
| Blood Transfusion Service Center | I-Cheng Yeh | https://doi.org/10.24432/C5GS39 | 1 |
| Ecoli | Kenta Nakai | https://doi.org/10.24432/C5388M | imU |
| Yeast | Kenta Nakai | https://doi.org/10.24432/C5KG68 | ME2 |
| Wine Quality | Cortez et al. | https://doi.org/10.24432/C56S3T | Quality >= 7 |
| Page Blocks Classification | Donato Malerba | https://doi.org/10.24432/C5J590 | Class != 1 |

All five datasets are distributed under the Creative Commons
Attribution 4.0 International (CC BY 4.0) license.

License: https://creativecommons.org/licenses/by/4.0/

Full dataset citations are available through the DOI records above.

The derived CSV files retain their respective source dataset
licenses, independently of the LeakBench software license.

## Acquisition

Datasets are retrieved using `tools/download_datasets.py` and the `ucimlrepo` package.

To reproduce dataset acquisition, run:

    python tools/download_datasets.py

All features are converted to numeric values. Original targets are converted to binary labels using the positive class definitions above.

For Wine Quality, only the white wine subset is retained. The wine color variable is used for subset selection and is not included as a model feature.

For Page Blocks, text blocks are assigned label 0 and all other block classes are assigned label 1.

No observations are removed from the selected dataset populations.

The generated CSV files are derived versions of the original UCI datasets.

## Dataset characteristics

| Dataset | Samples | Features | Positives | Negatives | Imbalance ratio |
|---|---:|---:|---:|---:|---:|
| Blood Transfusion | 748 | 4 | 178 | 570 | 3.20 |
| Ecoli | 336 | 7 | 35 | 301 | 8.60 |
| Yeast | 1484 | 8 | 51 | 1433 | 28.10 |
| Wine Quality | 4898 | 11 | 1060 | 3838 | 3.62 |
| Page Blocks | 5473 | 10 | 560 | 4913 | 8.77 |

The imbalance ratio is calculated as the number of negative samples divided by the number of positive samples.

## Data quality

| Dataset | Missing values | Duplicate rows | Duplicate feature rows | Constant features |
|---|---:|---:|---:|---:|
| Blood Transfusion | 0 | 215 | 246 | 0 |
| Ecoli | 0 | 0 | 0 | 0 |
| Yeast | 0 | 31 | 31 | 0 |
| Wine Quality | 0 | 937 | 937 | 0 |
| Page Blocks | 0 | 70 | 80 | 0 |

Duplicate counts exclude the first occurrence of each unique row or feature vector.

Dataset metadata, original class distributions and SHA-256 checksums are recorded in `raw/metadata.json`.

## Duplicate handling

Identical original feature vectors are assigned to the same group for group-aware cross-validation in the baseline, correct and controlled pipelines.

This prevents identical original feature vectors from appearing across training and test partitions without removing observations or resolving conflicting labels arbitrarily.

Identical feature vectors do not necessarily represent repeated measurements of the same individual.

The conventional incorrect pipeline uses ordinary stratified cross-validation after oversampling. Its results are reported separately because its splitting protocol and evaluation population differ.

## Validation

Five-fold grouped stratification was validated across thirty repetitions for each dataset.

All 750 folds satisfied the following requirements:

- No overlap between training and test feature groups.
- Both classes present in training and test partitions.
- At least six training observations per class.
- Consistent minority class in training partitions.
- Sufficient synthetic observations for matched controlled training sets.
- Every original observation appears in exactly one test fold per repetition.

## Limitations

Page Blocks contains observations originating from multiple documents. Document identifiers are unavailable in the acquired data, so document-level separation cannot be guaranteed.

Some dataset features are mathematically related. Standard SMOTE interpolation does not necessarily preserve these relationships.

The benchmark evaluates leakage under a consistent oversampling procedure rather than dataset-specific optimal preprocessing.