
import argparse
import json
import time
import multiprocessing as mp

from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd

from imblearn.over_sampling import SMOTE
from sklearn.model_selection import train_test_split

from reproduce_paper import generate_data, evaluate


# ============================================================
# 1. Controlled experimental pipelines
# ============================================================

def controlled_experiment(n=500, balance=10, seed=42):
    X, y = generate_data(n, balance, seed)

    # Create one fixed split for all pipelines
    train_idx, test_idx = train_test_split(
        np.arange(len(y)),
        test_size=0.2,
        random_state=seed,
        stratify=y
    )

    X_train, y_train = X[train_idx], y[train_idx]
    X_test, y_test = X[test_idx], y[test_idx]

    # Pipeline A: No oversampling
    baseline = evaluate(
        X_train, X_test, y_train, y_test
    )

    # Pipeline B: Correct SMOTE
    X_clean, y_clean = SMOTE(
        random_state=seed,
        k_neighbors=5
    ).fit_resample(X_train, y_train)

    correct = evaluate(
        X_clean, X_test, y_clean, y_test
    )

    # Pipeline C: Contaminated SMOTE
    X_full, y_full = SMOTE(
        random_state=seed,
        k_neighbors=5
    ).fit_resample(X, y)

    # Extract synthetic observations only
    X_synthetic = X_full[len(X):]
    y_synthetic = y_full[len(y):]

    # Match synthetic training sample counts
    required = len(X_clean) - len(X_train)

    rng = np.random.default_rng(seed)

    selected = rng.choice(
        len(X_synthetic),
        size=required,
        replace=False
    )

    X_leaky = np.vstack([
        X_train,
        X_synthetic[selected]
    ])

    y_leaky = np.concatenate([
        y_train,
        y_synthetic[selected]
    ])

    # Validate experimental controls
    assert len(np.intersect1d(train_idx, test_idx)) == 0

    assert X_clean.shape == X_leaky.shape

    assert np.array_equal(
        np.bincount(y_clean),
        np.bincount(y_leaky)
    )

    assert np.array_equal(
        X_clean[:len(X_train)], X_train
    )

    assert np.array_equal(
        X_leaky[:len(X_train)], X_train
    )

    assert np.array_equal(
        y_clean[:len(y_train)], y_train
    )

    assert np.array_equal(
        y_leaky[:len(y_train)], y_train
    )

    contaminated = evaluate(
        X_leaky, X_test, y_leaky, y_test
    )

    return {
        "baseline": baseline,
        "correct_smote": correct,
        "contaminated_smote": contaminated,
        "inflation": contaminated - correct,
        "original_train": len(X_train),
        "test_samples": len(X_test),
        "clean_train": len(X_clean),
        "contaminated_train": len(X_leaky),
        "synthetic_per_pipeline": required
    }


# ============================================================
# 2. Deterministic experiment execution
# ============================================================

def experiment_seed(n, balance, repetition):
    return int(
        np.random.SeedSequence(
            [2026, n, balance, repetition]
        ).generate_state(1)[0]
    )


def run_one(task):
    n, balance, repetition = task

    seed = experiment_seed(n, balance, repetition)

    result = controlled_experiment(n, balance, seed)

    return {
        "N": n,
        "Balance": balance,
        "repetition": repetition,
        "seed": seed,
        **result
    }


# ============================================================
# 3. Atomic checkpoint saving
# ============================================================

def save_checkpoint(rows, path):
    df = pd.DataFrame(rows).sort_values(
        ["N", "Balance", "repetition"]
    )

    temporary = path.with_suffix(".tmp")

    df.to_csv(temporary, index=False)

    temporary.replace(path)


# ============================================================
# 4. Checkpoint recovery and validation
# ============================================================

def load_checkpoint(raw_path, expected):
    if not raw_path.exists():
        return [], set()

    previous = pd.read_csv(
        raw_path,
        float_precision="round_trip"
    )

    keys = list(zip(
        previous["N"],
        previous["Balance"],
        previous["repetition"]
    ))

    if len(keys) != len(set(keys)):
        raise ValueError("Duplicate checkpoint records")

    if not set(keys).issubset(expected):
        raise ValueError("Incompatible checkpoint")

    rows = previous.to_dict("records")

    for row in rows:
        seed = experiment_seed(
            int(row["N"]),
            int(row["Balance"]),
            int(row["repetition"])
        )

        if row["seed"] != seed:
            raise ValueError("Checkpoint seed mismatch")

        scores = [
            row["baseline"],
            row["correct_smote"],
            row["contaminated_smote"]
        ]

        if not all(0 <= x <= 1 for x in scores):
            raise ValueError("Invalid checkpoint scores")

        if not np.isclose(
            row["inflation"],
            scores[2] - scores[1]
        ):
            raise ValueError("Invalid checkpoint inflation")

        if row["clean_train"] != row["contaminated_train"]:
            raise ValueError("Checkpoint training count mismatch")

        if (
            row["clean_train"] - row["original_train"]
            != row["synthetic_per_pipeline"]
        ):
            raise ValueError("Checkpoint synthetic count mismatch")

    return rows, set(keys)


# ============================================================
# 5. Statistical summary
# ============================================================

def generate_summary(df):
    return df.groupby(["N", "Balance"]).agg(
        repetitions=("inflation", "size"),

        baseline_mean=("baseline", "mean"),
        baseline_sd=("baseline", "std"),

        correct_mean=("correct_smote", "mean"),
        correct_sd=("correct_smote", "std"),

        contaminated_mean=("contaminated_smote", "mean"),
        contaminated_sd=("contaminated_smote", "std"),

        inflation_mean=("inflation", "mean"),
        inflation_sd=("inflation", "std"),

        positive_fraction=(
            "inflation",
            lambda x: (x > 0).mean()
        )
    ).reset_index()


# ============================================================
# 6. Main experiment runner
# ============================================================

def main():
    parser = argparse.ArgumentParser(
        description="LeakBench controlled leakage experiment"
    )

    parser.add_argument(
        "--workers",
        type=int,
        default=8
    )

    parser.add_argument(
        "--pilot",
        action="store_true"
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=None
    )

    args = parser.parse_args()

    if args.workers < 1:
        parser.error("--workers must be at least 1")

    # Experimental grid
    sizes = [500] if args.pilot else [250, 500, 1000]

    balances = [10, 25, 50, 75, 100]

    repetitions = 10 if args.pilot else 100

    root = Path(__file__).resolve().parents[1]

    output = args.output or (
        root / "results" / "controlled" /
        ("pilot" if args.pilot else "full")
    )

    output.mkdir(parents=True, exist_ok=True)

    raw_path = output / "raw.csv"

    tasks = [
        (n, b, r)
        for n in sizes
        for b in balances
        for r in range(repetitions)
    ]

    expected = set(tasks)

    # Recover previous results
    rows, completed = load_checkpoint(
        raw_path,
        expected
    )

    pending = [
        task for task in tasks
        if task not in completed
    ]

    preserved = len(rows)
    total = len(tasks)

    start = time.perf_counter()

    print("\n--- LeakBench controlled experiment ---")
    print(f"Total comparisons: {total}")
    print(f"Preserved: {preserved}")
    print(f"Remaining: {len(pending)}")
    print(f"Workers: {args.workers}", flush=True)

    def record_result(result):
        rows.append(result)

        finished = len(rows) - preserved

        if finished % 10 == 0 or len(rows) == total:
            save_checkpoint(rows, raw_path)

            elapsed = time.perf_counter() - start

            rate = finished / max(elapsed, 1e-9)

            eta = (total - len(rows)) / rate

            print(
                f"{len(rows)}/{total} | "
                f"Elapsed: {elapsed / 60:.1f} min | "
                f"ETA: {eta / 60:.1f} min",
                flush=True
            )

    # Execute remaining experiments
    if pending:
        try:
            if args.workers == 1:
                # True sequential execution
                for task in pending:
                    record_result(run_one(task))

            else:
                # Windows-compatible multiprocessing
                with ProcessPoolExecutor(
                    max_workers=args.workers,
                    mp_context=mp.get_context("spawn")
                ) as executor:

                    futures = {
                        executor.submit(run_one, task): task
                        for task in pending
                    }

                    try:
                        for future in as_completed(futures):
                            record_result(future.result())

                    except BaseException:
                        for future in futures:
                            future.cancel()

                        if rows:
                            save_checkpoint(rows, raw_path)

                        raise

        finally:
            if rows:
                save_checkpoint(rows, raw_path)

    else:
        print("Checkpoint complete. No experiments rerun.")

    # Load complete results
    df = pd.read_csv(
        raw_path,
        float_precision="round_trip"
    )

    if len(df) != total:
        raise RuntimeError("Experiment incomplete")

    # Generate statistical summary
    summary = generate_summary(df)

    summary.to_csv(
        output / "summary.csv",
        index=False
    )

    # Save experiment metadata
    metadata = {
        "sizes": sizes,
        "balances": balances,
        "repetitions": repetitions,
        "attempted": total,
        "completed": len(df),
        "workers": args.workers,
        "seed_base": 2026,
        "resumed_from_rows": preserved,
        "session_elapsed_seconds": (
            time.perf_counter() - start
        )
    }

    (output / "config.json").write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8"
    )

    print("\n--- Experiment summary ---")
    print(summary.to_string(index=False))

    print("\n--- Experiment metadata ---")
    print(json.dumps(metadata, indent=2))

    print("\nSaved to:", output)


# ============================================================
# 7. Windows multiprocessing entry point
# ============================================================

if __name__ == "__main__":
    mp.freeze_support()
    main()
