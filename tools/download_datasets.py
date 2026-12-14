
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from ucimlrepo import fetch_ucirepo

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "raw"

DATASETS = [
    ("blood_transfusion", 176, "1", "10.24432/C5GS39"),
    ("ecoli", 39, "imU", "10.24432/C5388M"),
    ("yeast", 110, "ME2", "10.24432/C5KG68"),
]


def download_dataset(name, uci_id, positive_class, doi):
    dataset = fetch_ucirepo(id=uci_id)

    X = dataset.data.features.copy()
    targets = dataset.data.targets.copy()

    if targets.shape[1] != 1:
        raise ValueError(f"{name}: Expected one target column")

    target = targets.iloc[:, 0]

    if target.isna().any():
        raise ValueError(f"{name}: Missing target values")

    target = target.astype(str).str.strip()

    if positive_class not in target.unique():
        raise ValueError(
            f"{name}: Available classes: {target.unique()}"
        )

    X = X.apply(pd.to_numeric, errors="raise")

    if not np.isfinite(X.to_numpy(dtype=float)).all():
        raise ValueError(f"{name}: Invalid feature values")

    y = (target == positive_class).astype(int)

    df = X.reset_index(drop=True)
    df["target"] = y.to_numpy()

    counts = df["target"].value_counts().sort_index()

    if len(counts) != 2:
        raise ValueError(f"{name}: Expected two classes")

    path = OUT / f"{name}.csv"
    df.to_csv(path, index=False)

    metadata = {
        "name": name,
        "uci_id": uci_id,
        "doi": doi,
        "source": f"https://doi.org/{doi}",
        "license": "CC BY 4.0",
        "positive_class": positive_class,
        "original_class_counts": {
            str(k): int(v)
            for k, v in target.value_counts().items()
        },
        "samples": len(df),
        "features": X.shape[1],
        "feature_names": X.columns.tolist(),
        "negative_samples": int(counts[0]),
        "positive_samples": int(counts[1]),
        "imbalance_ratio": float(counts[0] / counts[1]),
        "missing_values": int(df.isna().sum().sum()),
        "duplicate_rows": int(df.duplicated().sum()),
        "duplicate_feature_rows": int(X.duplicated().sum()),
        "constant_features": [
            col for col in X.columns
            if X[col].nunique() <= 1
        ],
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }

    print(f"\n{name}")
    print(json.dumps(metadata, indent=2))

    return metadata


def main():
    OUT.mkdir(parents=True, exist_ok=True)

    metadata = [
        download_dataset(*config)
        for config in DATASETS
    ]

    (OUT / "metadata.json").write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )

    print("\nDataset acquisition complete.")


if __name__ == "__main__":
    main()
