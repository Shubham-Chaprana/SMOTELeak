import json
from itertools import product
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import argparse


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "real_world" / "full"

METRICS = ["roc_auc", "average_precision"]

KEY = [
    "dataset",
    "model",
    "pipeline",
    "repetition",
    "fold",
]

MODEL_LABELS = {
    "logistic_regression": "Logistic Regression",
    "random_forest": "Random Forest",
    "xgboost": "XGBoost",
    "svm": "SVM",
    "knn": "KNN",
    "naive_bayes": "Naive Bayes",
}

DATASET_LABELS = {
    "blood_transfusion": "Blood Transfusion",
    "ecoli": "Ecoli",
    "yeast": "Yeast",
    "wine_quality": "Wine Quality",
    "page_blocks": "Page Blocks",
}

COMPARISONS = {
    "controlled_vs_correct": (
        "controlled_smote", "correct_smote"
    ),
    "correct_vs_baseline": (
        "correct_smote", "baseline"
    ),
    "incorrect_vs_correct": (
        "incorrect_smote", "correct_smote"
    ),
}


def load_results():
    df = pd.read_csv(
        OUT / "raw.csv",
        float_precision="round_trip",
    )

    config = json.loads(
        (OUT / "config.json").read_text(encoding="utf-8")
    )["experiment"]

    expected = set(product(
        config["datasets"],
        config["models"],
        config["pipelines"],
        range(config["repetitions"]),
        range(config["folds"]),
    ))

    actual = set(
        df[KEY].itertuples(index=False, name=None)
    )

    if df.duplicated(KEY).any():
        raise ValueError("Duplicate result records")

    if actual != expected:
        raise ValueError("Incomplete experimental results")

    values = df[METRICS].to_numpy()

    if not np.isfinite(values).all():
        raise ValueError("Non-finite metric values")

    if ((values < 0) | (values > 1)).any():
        raise ValueError("Metrics outside valid range")

    return df, config


def validate_matched_pipelines(df):
    matched = df[
        df["pipeline"].isin([
            "baseline",
            "correct_smote",
            "controlled_smote",
        ])
    ]

    key = ["dataset", "model", "repetition", "fold"]

    for column in [
        "test_samples",
        "test_positives",
        "split_seed",
        "model_seed",
    ]:
        counts = matched.groupby(key)[column].nunique()

        if not counts.eq(1).all():
            raise ValueError(f"Mismatch in {column}")

    oversampled = matched[
        matched["pipeline"] != "baseline"
    ]

    for column in [
        "train_samples",
        "train_positives",
        "smote_seed",
    ]:
        counts = oversampled.groupby(key)[column].nunique()

        if not counts.eq(1).all():
            raise ValueError(f"Mismatch in {column}")

    print("Matched pipeline metadata validated.")


def summarize(df):
    repetition = df.groupby(
        ["dataset", "model", "pipeline", "repetition"],
        as_index=False,
    )[METRICS].mean()

    repetition.to_csv(
        OUT / "repetition_summary.csv",
        index=False,
    )

    pipeline_summary = repetition.groupby(
        ["dataset", "model", "pipeline"]
    )[METRICS].agg(["mean", "std", "min", "max"])

    pipeline_summary.columns = [
        f"{metric}_{stat}"
        for metric, stat in pipeline_summary.columns
    ]

    pipeline_summary.reset_index().to_csv(
        OUT / "pipeline_summary.csv",
        index=False,
    )

    return repetition


def calculate_differences(repetition):
    rows = []

    for metric in METRICS:
        wide = repetition.pivot(
            index=["dataset", "model", "repetition"],
            columns="pipeline",
            values=metric,
        )

        for comparison, (first, second) in COMPARISONS.items():
            differences = (
                wide[first] - wide[second]
            ).rename("difference").reset_index()

            differences["metric"] = metric
            differences["comparison"] = comparison

            rows.append(differences)

    paired = pd.concat(rows, ignore_index=True)

    paired.to_csv(
        OUT / "paired_differences.csv",
        index=False,
    )

    summary = paired.groupby(
        ["dataset", "model", "metric", "comparison"]
    )["difference"].agg(
        repetitions="count",
        mean="mean",
        std="std",
        median="median",
        minimum="min",
        maximum="max",
        positive=lambda x: (x > 0).sum(),
        zero=lambda x: (x == 0).sum(),
        negative=lambda x: (x < 0).sum(),
    ).reset_index()

    summary["positive_fraction"] = (
        summary["positive"] / summary["repetitions"]
    )

    summary.to_csv(
        OUT / "statistical_summary.csv",
        index=False,
    )

    return paired, summary


def save_figure(fig, name):
    fig.tight_layout()

    fig.savefig(
        OUT / f"{name}.png",
        dpi=300,
        bbox_inches="tight",
    )

    fig.savefig(
        OUT / f"{name}.svg",
        bbox_inches="tight",
    )

    plt.close(fig)


def plot_heatmap(summary, comparison, metric, config):
    selected = summary[
        (summary["comparison"] == comparison)
        & (summary["metric"] == metric)
    ]

    table = selected.pivot(
        index="dataset",
        columns="model",
        values="mean",
    ).reindex(
        index=config["datasets"],
        columns=config["models"],
    )

    values = table.to_numpy()

    limit = max(np.abs(values).max(), 1e-6)

    fig, ax = plt.subplots(figsize=(9, 4.5))

    image = ax.imshow(
        values,
        cmap="RdBu",
        vmin=-limit,
        vmax=limit,
        aspect="auto",
    )

    ax.set_xticks(
        range(len(table.columns)),
        [MODEL_LABELS[m] for m in table.columns],
        rotation=30,
        ha="right",
    )

    ax.set_yticks(
        range(len(table.index)),
        [DATASET_LABELS[d] for d in table.index],
    )

    for i in range(values.shape[0]):
        for j in range(values.shape[1]):
            value = values[i, j]

            color = (
                "white"
                if abs(value) > 0.65 * limit
                else "black"
            )

            ax.text(
                j, i,
                f"{value:+.4f}",
                ha="center",
                va="center",
                fontsize=9,
                color=color,
            )

    metric_label = (
        "ROC-AUC" if metric == "roc_auc"
        else "Average Precision"
    )

    titles = {
        "controlled_vs_correct": "Controlled SMOTE - Correct SMOTE",
        "correct_vs_baseline": "Correct SMOTE - Baseline",
        "incorrect_vs_correct": "Incorrect SMOTE - Correct SMOTE",
    }

    ax.set_title(
        f"{titles[comparison]} ({metric_label})"
    )

    fig.colorbar(
        image,
        ax=ax,
        label=f"Mean {metric_label} difference",
    )

    save_figure(fig, f"{comparison}_{metric}")


def plot_distributions(paired, metric, config):
    selected = paired[
        (paired["comparison"] == "controlled_vs_correct")
        & (paired["metric"] == metric)
    ]

    fig, axes = plt.subplots(
        len(config["datasets"]),
        1,
        figsize=(10, 12),
        sharex=True,
    )

    for ax, dataset in zip(axes, config["datasets"]):
        data = [
            selected.loc[
                (selected["dataset"] == dataset)
                & (selected["model"] == model),
                "difference",
            ].to_numpy()
            for model in config["models"]
        ]

        ax.boxplot(
            data,
            orientation="horizontal",
            tick_labels=[
                MODEL_LABELS[m]
                for m in config["models"]
            ],
            showfliers=True,
        )

        ax.axvline(
            0, color="black", linestyle="--", linewidth=0.8
        )

        ax.set_title(DATASET_LABELS[dataset], loc="left")
        ax.grid(axis="x", alpha=0.2)

    label = (
        "ROC-AUC" if metric == "roc_auc"
        else "Average Precision"
    )

    axes[-1].set_xlabel(
        f"Controlled minus correct SMOTE ({label})"
    )

    save_figure(fig, f"controlled_distribution_{metric}")


def plot_pipeline_comparison(repetition, config):
    pipelines = [
        "baseline",
        "correct_smote",
        "controlled_smote",
        "incorrect_smote",
    ]

    labels = [
        "Baseline",
        "Correct",
        "Controlled",
        "Incorrect",
    ]

    fig, axes = plt.subplots(
        len(config["datasets"]),
        1,
        figsize=(11, 13),
        sharex=True,
        sharey=True,
    )

    x = np.arange(len(config["models"]))
    width = 0.19

    for ax, dataset in zip(axes, config["datasets"]):
        selected = repetition[
            repetition["dataset"] == dataset
        ]

        means = selected.groupby(
            ["model", "pipeline"]
        )["roc_auc"].mean().unstack()

        means = means.reindex(config["models"])

        for i, pipeline in enumerate(pipelines):
            ax.bar(
                x + (i - 1.5) * width,
                means[pipeline],
                width,
                label=labels[i],
                hatch="//" if pipeline == "incorrect_smote" else None,
            )

        ax.set_title(DATASET_LABELS[dataset], loc="left")
        ax.set_ylabel("ROC-AUC")
        ax.set_ylim(0, 1.05)
        ax.grid(axis="y", alpha=0.2)

    axes[0].legend(ncol=4, loc="lower right")

    axes[-1].set_xticks(
        x,
        [MODEL_LABELS[m] for m in config["models"]],
        rotation=25,
        ha="right",
    )

    fig.suptitle(
        "Pipeline comparison\n"
        "Incorrect pipeline uses a different evaluation population"
    )

    save_figure(fig, "pipeline_comparison")


def print_summary(summary):
    for comparison in COMPARISONS:
        for metric in METRICS:
            selected = summary[
                (summary["comparison"] == comparison)
                & (summary["metric"] == metric)
            ]

            values = selected["mean"]

            print(f"\n{comparison}: {metric}")
            print(f"Combinations: {len(values)}")
            print(f"Mean difference: {values.mean():.6f}")
            print(f"Median difference: {values.median():.6f}")
            print(f"Minimum: {values.min():.6f}")
            print(f"Maximum: {values.max():.6f}")
            print(f"Positive combinations: {(values > 0).sum()}")
            print(f"Zero combinations: {(values == 0).sum()}")
            print(f"Negative combinations: {(values < 0).sum()}")

            if comparison == "controlled_vs_correct":
                print(
                    "Positive repetition differences:",
                    int(selected["positive"].sum()),
                    "/",
                    int(selected["repetitions"].sum()),
                )

                print("\nMean difference by classifier:")
                print(
                    selected.groupby("model")["mean"]
                    .mean()
                    .sort_values(ascending=False)
                    .round(6)
                )

                print("\nMean difference by dataset:")
                print(
                    selected.groupby("dataset")["mean"]
                    .mean()
                    .sort_values(ascending=False)
                    .round(6)
                )


def main():
    global OUT

    parser = argparse.ArgumentParser(
        description="Analyze real-world leakage experiments"
    )

    parser.add_argument(
        "--input",
        type=Path,
        default=ROOT / "results" / "real_world" / "full",
        help="Directory containing full experimental results"
    )

    args = parser.parse_args()
    OUT = args.input.resolve()

    df, config = load_results()

    print(f"Validated {len(df)} result records.")

    validate_matched_pipelines(df)

    repetition = summarize(df)
    paired, summary = calculate_differences(repetition)

    assert len(repetition) == 3600
    assert len(paired) == 5400
    assert len(summary) == 180
    assert summary["repetitions"].eq(30).all()

    for metric in METRICS:
        for comparison in [
            "controlled_vs_correct",
            "correct_vs_baseline",
        ]:
            plot_heatmap(
                summary, comparison, metric, config
            )

        plot_distributions(paired, metric, config)

    plot_pipeline_comparison(repetition, config)

    print_summary(summary)

    print("\nAnalysis complete.")
    print(f"Results saved to: {OUT}")


if __name__ == "__main__":
    main()