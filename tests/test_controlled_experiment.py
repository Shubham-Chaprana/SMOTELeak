
import sys
from pathlib import Path

import pytest

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1] / "src")
)

from controlled_experiment import controlled_experiment


def test_matched_training_counts():
    r = controlled_experiment(n=500, balance=10, seed=42)

    assert r["original_train"] == 440
    assert r["test_samples"] == 110
    assert r["clean_train"] == 800
    assert r["contaminated_train"] == 800
    assert r["synthetic_per_pipeline"] == 360


def test_balanced_negative_control():
    r = controlled_experiment(n=250, balance=100, seed=42)

    assert r["synthetic_per_pipeline"] == 0
    assert r["baseline"] == r["correct_smote"]
    assert r["correct_smote"] == r["contaminated_smote"]
    assert r["inflation"] == 0


def test_deterministic_execution():
    first = controlled_experiment(n=250, balance=10, seed=42)
    second = controlled_experiment(n=250, balance=10, seed=42)

    assert first == second


@pytest.mark.parametrize("balance", [10, 25, 50, 75, 100])
def test_experimental_conditions(balance):
    r = controlled_experiment(n=250, balance=balance, seed=42)

    assert r["clean_train"] == r["contaminated_train"]

    assert (
        r["clean_train"] - r["original_train"]
        == r["synthetic_per_pipeline"]
    )

    for key in [
        "baseline",
        "correct_smote",
        "contaminated_smote"
    ]:
        assert 0 <= r[key] <= 1

    assert r["inflation"] == pytest.approx(
        r["contaminated_smote"] - r["correct_smote"]
    )
