import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1] / "src")
)

from real_world_experiment import (
    DATASETS,
    MODELS,
    PIPELINES,
    build_model,
    load_dataset,
    make_seed,
    prepare_controlled_pipelines,
    validate_split,
    save_checkpoint,
    load_checkpoint,
)

from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler


@pytest.fixture
def dataset():
    return load_dataset("ecoli")


@pytest.fixture
def split(dataset):
    X, y, groups = dataset

    cv = StratifiedGroupKFold(
        n_splits=5,
        shuffle=True,
        random_state=2026,
    )

    return next(cv.split(X, y, groups))


@pytest.fixture
def pipelines(dataset, split):
    X, y, _ = dataset
    train, test = split

    return prepare_controlled_pipelines(
        X, y, train, test, seed=42
    )


@pytest.mark.parametrize("name", list(DATASETS))
def test_dataset_integrity(name):
    X, y, groups = load_dataset(name)

    expected = {
        "blood_transfusion": (748, 4, 178),
        "ecoli": (336, 7, 35),
        "yeast": (1484, 8, 51),
    }

    samples, features, positives = expected[name]

    assert X.shape == (samples, features)
    assert len(y) == len(groups) == samples
    assert y.sum() == positives
    assert np.isfinite(X).all()


@pytest.mark.parametrize("name", list(DATASETS))
def test_grouped_folds(name):
    X, y, groups = load_dataset(name)

    for repetition in range(10):
        cv = StratifiedGroupKFold(
            n_splits=5,
            shuffle=True,
            random_state=2026 + repetition,
        )

        seen = []

        for train, test in cv.split(X, y, groups):
            validate_split(y, groups, train, test)
            seen.extend(test.tolist())

            assert not np.intersect1d(
                train, test
            ).size

        assert sorted(seen) == list(range(len(y)))


def test_identical_test_sets(pipelines):
    _, _, X_test, y_test = pipelines["baseline"]

    for data in pipelines.values():
        np.testing.assert_array_equal(data[2], X_test)
        np.testing.assert_array_equal(data[3], y_test)


def test_matched_training_sizes(pipelines):
    X_clean, y_clean, _, _ = pipelines["correct_smote"]
    X_controlled, y_controlled, _, _ = pipelines[
        "controlled_smote"
    ]

    assert X_clean.shape == X_controlled.shape

    np.testing.assert_array_equal(
        np.bincount(y_clean),
        np.bincount(y_controlled),
    )

    assert np.bincount(y_clean)[0] == np.bincount(y_clean)[1]


def test_original_training_preserved(pipelines):
    X_train, y_train, _, _ = pipelines["baseline"]

    n = len(y_train)

    for name in ["correct_smote", "controlled_smote"]:
        X_resampled, y_resampled, _, _ = pipelines[name]

        np.testing.assert_array_equal(
            X_resampled[:n], X_train
        )

        np.testing.assert_array_equal(
            y_resampled[:n], y_train
        )


def test_training_only_scaling(dataset, split, pipelines):
    X, y, _ = dataset
    train, test = split

    scaler = StandardScaler().fit(X[train])

    X_train, y_train, X_test, y_test = pipelines["baseline"]

    np.testing.assert_allclose(
        X_train, scaler.transform(X[train])
    )

    np.testing.assert_allclose(
        X_test, scaler.transform(X[test])
    )

    np.testing.assert_array_equal(y_train, y[train])
    np.testing.assert_array_equal(y_test, y[test])


def test_deterministic_sampling(dataset, split):
    X, y, _ = dataset
    train, test = split

    first = prepare_controlled_pipelines(
        X, y, train, test, seed=42
    )

    second = prepare_controlled_pipelines(
        X, y, train, test, seed=42
    )

    for name in first:
        for a, b in zip(first[name], second[name]):
            np.testing.assert_array_equal(a, b)


def test_synthetic_samples_differ(pipelines):
    n = len(pipelines["baseline"][1])

    clean = pipelines["correct_smote"][0][n:]
    controlled = pipelines["controlled_smote"][0][n:]

    assert len(clean) > 0
    assert not np.array_equal(clean, controlled)


def test_seed_reproducibility():
    assert make_seed(2026, 39, 0) == make_seed(2026, 39, 0)
    assert make_seed(2026, 39, 0) != make_seed(2026, 39, 1)


@pytest.mark.parametrize("name", MODELS)
def test_model_predictions(name, pipelines):
    X_train, y_train, X_test, _ = pipelines["correct_smote"]

    model = build_model(name, seed=42)
    model.fit(X_train, y_train)

    probabilities = model.predict_proba(X_test)

    assert probabilities.shape == (len(X_test), 2)
    assert np.isfinite(probabilities).all()
    assert ((probabilities >= 0) & (probabilities <= 1)).all()

    np.testing.assert_allclose(
        probabilities.sum(axis=1), 1.0, atol=1e-6
    )


@pytest.fixture
def checkpoint_rows():
    return [
        {
            "dataset": "ecoli",
            "repetition": 0,
            "fold": fold,
            "model": model,
            "pipeline": pipeline,
            "roc_auc": 0.75,
            "average_precision": 0.60,
        }
        for fold in range(5)
        for model in MODELS
        for pipeline in PIPELINES
    ]


def test_checkpoint_roundtrip(tmp_path, checkpoint_rows):
    path = tmp_path / "raw.csv"

    save_checkpoint(checkpoint_rows, path)

    rows, completed = load_checkpoint(
        path, [("ecoli", 0)]
    )

    assert len(rows) == 60
    assert completed == {("ecoli", 0)}


def test_incomplete_checkpoint(tmp_path, checkpoint_rows):
    path = tmp_path / "raw.csv"

    save_checkpoint(checkpoint_rows[:-1], path)

    with pytest.raises(ValueError):
        load_checkpoint(path, [("ecoli", 0)])


def test_duplicate_checkpoint(tmp_path, checkpoint_rows):
    path = tmp_path / "raw.csv"

    rows = checkpoint_rows + [checkpoint_rows[0]]

    pd.DataFrame(rows).to_csv(path, index=False)

    with pytest.raises(ValueError):
        load_checkpoint(path, [("ecoli", 0)])