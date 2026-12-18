
import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import argparse
import hashlib
import json
import multiprocessing as mp
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

from imblearn.over_sampling import SMOTE
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from xgboost import XGBClassifier



ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "raw"
DATASETS = {
    "blood_transfusion": 176,
    "ecoli": 39,
    "yeast": 110,
    "wine_quality": 186,
    "page_blocks": 78,
}
MODELS = [
    "logistic_regression",
    "random_forest",
    "xgboost",
    "svm",
    "knn",
    "naive_bayes",
]
PIPELINES = [
    "baseline",
    "correct_smote",
    "incorrect_smote",
    "controlled_smote",
]

FOLDS = 5
BASE_SEED = 2026


def make_seed(*values):
    return int(
        np.random.SeedSequence(values).generate_state(1)[0]
    )


def load_dataset(name):
    path = DATA / f"{name}.csv"

    metadata = json.loads(
        (DATA / "metadata.json").read_text(encoding="utf-8")
    )

    info = next(item for item in metadata if item["name"] == name)

    checksum = hashlib.sha256(path.read_bytes()).hexdigest()

    if checksum != info["sha256"]:
        raise ValueError(f"{name}: Dataset checksum mismatch")

    df = pd.read_csv(path)

    features = df.drop(columns="target")

    X = features.to_numpy(dtype=float)
    y = df["target"].to_numpy(dtype=int)

    groups = features.groupby(
        list(features.columns), sort=False
    ).ngroup().to_numpy()

    if not np.isfinite(X).all():
        raise ValueError(f"{name}: Invalid features")

    if set(np.unique(y)) != {0, 1}:
        raise ValueError(f"{name}: Invalid labels")

    if len(X) != info["samples"]:
        raise ValueError(f"{name}: Unexpected sample count")

    return X, y, groups


def build_model(name, seed):
    if name == "logistic_regression":
        return LogisticRegression(
            max_iter=1000,
            random_state=seed,
        )

    if name == "random_forest":
        return RandomForestClassifier(
            n_estimators=100,
            random_state=seed,
            n_jobs=1,
        )

    if name == "xgboost":
        return XGBClassifier(
            n_estimators=100,
            max_depth=3,
            learning_rate=0.1,
            tree_method="hist",
            eval_metric="logloss",
            random_state=seed,
            n_jobs=1,
        )

    if name == "svm":
        return SVC(
            kernel="rbf",
            C=1.0,
            gamma="scale",
            probability=False,
            random_state=seed,
            cache_size=200,
        )

    if name == "knn":
        return KNeighborsClassifier(
            n_neighbors=5,
            weights="uniform",
            n_jobs=1,
        )

    if name == "naive_bayes":
        return GaussianNB()

    raise ValueError(f"Unknown model: {name}")

def oversample(X, y, seed):
    return SMOTE(
        random_state=seed,
        k_neighbors=5,
    ).fit_resample(X, y)


def validate_split(y, groups, train, test):
    if np.intersect1d(groups[train], groups[test]).size:
        raise ValueError("Training and test groups overlap")

    train_counts = np.bincount(y[train], minlength=2)
    test_counts = np.bincount(y[test], minlength=2)

    if train_counts.min() < 6:
        raise ValueError("Insufficient training samples for SMOTE")

    if test_counts.min() < 1:
        raise ValueError("Test partition contains only one class")


def prepare_controlled_pipelines(X, y, train, test, seed):
    scaler = StandardScaler()
    scaler.fit(X[train])

    X_scaled = scaler.transform(X)

    X_train = X_scaled[train]
    y_train = y[train]

    X_test = X_scaled[test]
    y_test = y[test]

    X_clean, y_clean = oversample(
        X_train, y_train, seed
    )

    synthetic_count = len(X_clean) - len(X_train)

    X_full, y_full = oversample(
        X_scaled, y, seed
    )

    # Original observations precede synthetic observations.
    if not np.array_equal(X_full[:len(X)], X_scaled):
        raise ValueError("Unexpected SMOTE output ordering")

    if not np.array_equal(y_full[:len(y)], y):
        raise ValueError("Unexpected SMOTE label ordering")

    X_synthetic = X_full[len(X):]
    y_synthetic = y_full[len(y):]

    if synthetic_count > len(X_synthetic):
        raise ValueError("Insufficient contaminated synthetic samples")

    rng = np.random.default_rng(seed)

    selected = rng.choice(
        len(X_synthetic),
        size=synthetic_count,
        replace=False,
    )

    X_controlled = np.concatenate(
        [X_train, X_synthetic[selected]], axis=0
    )

    y_controlled = np.concatenate(
        [y_train, y_synthetic[selected]]
    )

    if len(X_clean) != len(X_controlled):
        raise ValueError("Training sizes differ")

    if not np.array_equal(
        np.bincount(y_clean, minlength=2),
        np.bincount(y_controlled, minlength=2),
    ):
        raise ValueError("Training class distributions differ")

    return {
        "baseline": (
            X_train, y_train, X_test, y_test
        ),
        "correct_smote": (
            X_clean, y_clean, X_test, y_test
        ),
        "controlled_smote": (
            X_controlled, y_controlled, X_test, y_test
        ),
    }


def evaluate(
    dataset,
    model_name,
    pipeline,
    repetition,
    fold,
    seed,
    data,
):
    X_train, y_train, X_test, y_test = data

    model = build_model(model_name, seed)
    model.fit(X_train, y_train)

    if model_name == "svm":
        scores = model.decision_function(X_test)
    else:
        scores = model.predict_proba(X_test)[:, 1]

    return {
        "dataset": dataset,
        "model": model_name,
        "pipeline": pipeline,
        "repetition": repetition,
        "fold": fold,
        "model_seed": seed,
        "train_samples": len(y_train),
        "train_positives": int(y_train.sum()),
        "test_samples": len(y_test),
        "test_positives": int(y_test.sum()),
        "roc_auc": float(roc_auc_score(y_test, scores)),
        "average_precision": float(
            average_precision_score(y_test, scores)
        ),
    }

def run_repetition(task):
    name, repetition = task

    X, y, groups = load_dataset(name)

    dataset_id = DATASETS[name]
    split_seed = BASE_SEED + repetition

    rows = []

    grouped_cv = StratifiedGroupKFold(
        n_splits=FOLDS,
        shuffle=True,
        random_state=split_seed,
    )

    for fold, (train, test) in enumerate(
        grouped_cv.split(X, y, groups)
    ):
        validate_split(y, groups, train, test)

        smote_seed = make_seed(
            BASE_SEED, dataset_id, repetition, fold
        )

        pipelines = prepare_controlled_pipelines(
            X, y, train, test, smote_seed
        )

        for model_index, model_name in enumerate(MODELS):
            model_seed = make_seed(
                BASE_SEED,
                dataset_id,
                repetition,
                fold,
                model_index,
                1,
            )

            for pipeline, data in pipelines.items():
                row = evaluate(
                    name,
                    model_name,
                    pipeline,
                    repetition,
                    fold,
                    model_seed,
                    data,
                )

                row["split_seed"] = split_seed
                row["smote_seed"] = (
                    -1 if pipeline == "baseline" else smote_seed
                )

                rows.append(row)

    # Deliberately incorrect workflow:
    # scaling and SMOTE before cross-validation.
    X_global = StandardScaler().fit_transform(X)

    global_smote_seed = make_seed(
        BASE_SEED, dataset_id, repetition, 100
    )

    X_resampled, y_resampled = oversample(
        X_global, y, global_smote_seed
    )

    incorrect_cv = StratifiedKFold(
        n_splits=FOLDS,
        shuffle=True,
        random_state=split_seed,
    )

    for fold, (train, test) in enumerate(
        incorrect_cv.split(X_resampled, y_resampled)
    ):
        data = (
            X_resampled[train],
            y_resampled[train],
            X_resampled[test],
            y_resampled[test],
        )

        for model_index, model_name in enumerate(MODELS):
            model_seed = make_seed(
                BASE_SEED,
                dataset_id,
                repetition,
                fold,
                model_index,
                1,
            )

            row = evaluate(
                name,
                model_name,
                "incorrect_smote",
                repetition,
                fold,
                model_seed,
                data,
            )

            row["split_seed"] = split_seed
            row["smote_seed"] = global_smote_seed

            rows.append(row)

    return rows


def save_checkpoint(rows, path):
    df = pd.DataFrame(rows)

    df = df.sort_values([
        "dataset",
        "repetition",
        "fold",
        "model",
        "pipeline",
    ])

    temporary = path.with_suffix(".tmp")

    df.to_csv(temporary, index=False)
    temporary.replace(path)


def write_json(path, data):
    temporary = path.with_suffix(".tmp")

    temporary.write_text(
        json.dumps(data, indent=2),
        encoding="utf-8",
    )

    temporary.replace(path)


def load_checkpoint(path, tasks):
    if not path.exists():
        return [], set()

    df = pd.read_csv(path, float_precision="round_trip")

    key = [
        "dataset",
        "repetition",
        "fold",
        "model",
        "pipeline",
    ]

    if df.duplicated(key).any():
        raise ValueError("Duplicate checkpoint records")

    metrics = df[["roc_auc", "average_precision"]]

    if not np.isfinite(metrics.to_numpy()).all():
        raise ValueError("Invalid checkpoint metrics")

    if ((metrics < 0) | (metrics > 1)).any().any():
        raise ValueError("Checkpoint metrics out of range")

    completed = set()
    allowed_tasks = set(tasks)

    expected = {
        (fold, model, pipeline)
        for fold in range(FOLDS)
        for model in MODELS
        for pipeline in PIPELINES
    }

    for (name, repetition), group in df.groupby(
        ["dataset", "repetition"]
    ):
        task = (name, int(repetition))

        if task not in allowed_tasks:
            raise ValueError("Unexpected checkpoint task")

        actual = set(
            group[
                ["fold", "model", "pipeline"]
            ].itertuples(index=False, name=None)
        )

        if actual != expected:
            raise ValueError(f"Incomplete checkpoint task: {task}")

        completed.add(task)

    return df.to_dict("records"), completed


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--repetitions", type=int, default=30
    )

    parser.add_argument(
        "--workers", type=int, default=8
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "results" / "real_world" / "full",
    )

    args = parser.parse_args()

    if args.repetitions < 1 or args.workers < 1:
        parser.error("Repetitions and workers must be positive")

    output = args.output
    output.mkdir(parents=True, exist_ok=True)

    raw_path = output / "raw.csv"
    config_path = output / "config.json"

    checksums = {}

    for name in DATASETS:
        load_dataset(name)

        checksums[name] = hashlib.sha256(
            (DATA / f"{name}.csv").read_bytes()
        ).hexdigest()

    config = {
        "datasets": list(DATASETS),
        "dataset_checksums": checksums,
        "models": MODELS,
        "pipelines": PIPELINES,
        "folds": FOLDS,
        "repetitions": args.repetitions,
        "base_seed": BASE_SEED,
        "script_sha256": hashlib.sha256(
            Path(__file__).read_bytes()
        ).hexdigest(),
    }

    if config_path.exists():
        previous = json.loads(
            config_path.read_text(encoding="utf-8")
        )

        if previous["experiment"] != config:
            raise ValueError("Checkpoint configuration mismatch")

        run_info = previous

    else:
        if raw_path.exists():
            raise ValueError("Checkpoint exists without configuration")

        run_info = {
            "experiment": config,
            "runs": [],
        }

        write_json(config_path, run_info)

    tasks = [
        (name, repetition)
        for name in DATASETS
        for repetition in range(args.repetitions)
    ]

    rows, completed = load_checkpoint(raw_path, tasks)

    pending = [
        task for task in tasks
        if task not in completed
    ]

    print(f"Completed tasks: {len(completed)}/{len(tasks)}")
    print(f"Pending tasks: {len(pending)}")
    print(f"Workers: {args.workers}")

    if not pending:
        print("Experiment already complete.")
        return

    start = time.perf_counter()

    def record(result, task):
        rows.extend(result)
        completed.add(task)

        save_checkpoint(rows, raw_path)

        elapsed = time.perf_counter() - start

        print(
            f"{len(completed)}/{len(tasks)} | "
            f"{task[0]} repetition {task[1]} | "
            f"{elapsed:.1f}s",
            flush=True,
        )

    try:
        if args.workers == 1:
            for task in pending:
                record(run_repetition(task), task)

        else:
            with ProcessPoolExecutor(
                max_workers=args.workers,
                mp_context=mp.get_context("spawn"),
            ) as executor:
                futures = {
                    executor.submit(run_repetition, task): task
                    for task in pending
                }

                for future in as_completed(futures):
                    record(future.result(), futures[future])

    finally:
        run_info["runs"].append({
            "workers": args.workers,
            "elapsed_seconds": time.perf_counter() - start,
            "completed_tasks": len(completed),
            "total_tasks": len(tasks),
        })

        write_json(config_path, run_info)

    expected_rows = (
        len(tasks)
        * FOLDS
        * len(MODELS)
        * len(PIPELINES)
    )

    if len(rows) != expected_rows:
        raise ValueError("Unexpected final result count")

    print(f"\nCompleted model fits: {len(rows)}")
    print(f"Results: {raw_path}")


if __name__ == "__main__":
    mp.freeze_support()
    main()
