
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from scipy.stats import t
import argparse

ROOT = Path(__file__).resolve().parents[1]

parser = argparse.ArgumentParser(
    description="Analyze controlled leakage experiments"
)

parser.add_argument(
    "--input",
    type=Path,
    default=ROOT / "results" / "controlled" / "full",
    help="Directory containing full experimental results"
)

args = parser.parse_args()
OUT = args.input.resolve()

df = pd.read_csv(
    OUT / "raw.csv",
    float_precision="round_trip"
)

# Validate experimental records
keys = ["N", "Balance", "repetition"]

assert len(df) == 1500
assert not df.duplicated(keys).any()

expected = {
    (n, b, r)
    for n in [250, 500, 1000]
    for b in [10, 25, 50, 75, 100]
    for r in range(100)
}

assert set(df[keys].itertuples(
    index=False, name=None
)) == expected

for row in df.itertuples():
    seed = int(np.random.SeedSequence([
        2026, row.N, row.Balance, row.repetition
    ]).generate_state(1)[0])

    assert row.seed == seed

scores = [
    "baseline",
    "correct_smote",
    "contaminated_smote"
]

assert df[scores].notna().all().all()
assert df[scores].ge(0).all().all()
assert df[scores].le(1).all().all()

assert np.allclose(
    df["inflation"],
    df["contaminated_smote"] - df["correct_smote"]
)

assert (
    df["clean_train"] == df["contaminated_train"]
).all()

assert (
    df["clean_train"] - df["original_train"]
    == df["synthetic_per_pipeline"]
).all()

balanced = df[df["Balance"] == 100]

assert (balanced["synthetic_per_pipeline"] == 0).all()
assert (balanced["baseline"] == balanced["correct_smote"]).all()
assert (balanced["correct_smote"] == balanced["contaminated_smote"]).all()

# Calculate paired confidence intervals
records = []

for (n, balance), group in df.groupby(["N", "Balance"]):
    differences = group["inflation"]

    count = len(differences)
    mean = differences.mean()
    sd = differences.std(ddof=1)

    margin = t.ppf(0.975, count - 1) * sd / np.sqrt(count)

    records.append({
        "N": n,
        "Balance": balance,
        "repetitions": count,
        "baseline_mean": group["baseline"].mean(),
        "correct_mean": group["correct_smote"].mean(),
        "contaminated_mean": group["contaminated_smote"].mean(),
        "inflation_mean": mean,
        "inflation_sd": sd,
        "ci95_lower": mean - margin,
        "ci95_upper": mean + margin,
        "positive_runs": int((differences > 0).sum())
    })

summary = pd.DataFrame(records)

summary.to_csv(
    OUT / "statistical_summary.csv",
    index=False
)

plt.rcParams.update({
    "font.size": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 150
})


def save_figure(fig, name):
    fig.tight_layout()

    for extension in ["png", "svg"]:
        fig.savefig(
            OUT / f"{name}.{extension}",
            dpi=300,
            bbox_inches="tight"
        )

    plt.close(fig)


# Figure 1: Inflation with paired confidence intervals
fig, ax = plt.subplots(figsize=(8, 5))

for n, group in summary.groupby("N"):
    x = group["Balance"].to_numpy()
    y = group["inflation_mean"].to_numpy()

    line, = ax.plot(
        x, y,
        marker="o",
        label=f"N = {n}"
    )

    ax.fill_between(
        x,
        group["ci95_lower"].to_numpy(),
        group["ci95_upper"].to_numpy(),
        color=line.get_color(),
        alpha=0.15
    )

ax.axhline(0, color="black", linestyle="--", linewidth=1)

ax.set(
    xlabel="Minority-to-majority ratio (%)",
    ylabel="Mean paired ROC-AUC difference",
    title="Performance inflation on fixed original test sets",
    xticks=[10, 25, 50, 75, 100]
)

ax.legend()
ax.grid(alpha=0.2)

save_figure(fig, "controlled_inflation")


# Figure 2: Comparison of all three pipelines
fig, axes = plt.subplots(
    1, 3,
    figsize=(14, 4.5),
    sharey=True
)

for ax, (n, group) in zip(
    axes, summary.groupby("N")
):
    for column, label, color in [
        ("baseline_mean", "Baseline", "#64748b"),
        ("correct_mean", "Correct SMOTE", "#16803c"),
        ("contaminated_mean", "Contaminated SMOTE", "#c53030")
    ]:
        ax.plot(
            group["Balance"],
            group[column],
            marker="o",
            label=label,
            color=color
        )

    ax.axhline(
        0.5,
        linestyle="--",
        color="black",
        linewidth=1
    )

    ax.set(
        title=f"N = {n}",
        xlabel="Class balance (%)",
        ylim=(0.35, 0.95),
        xticks=[10, 25, 50, 75, 100]
    )

    ax.grid(alpha=0.2)

axes[0].set_ylabel("Mean ROC-AUC")
axes[-1].legend(fontsize=9)

fig.suptitle("Controlled comparison of oversampling pipelines")

save_figure(fig, "controlled_pipeline_comparison")


# Figure 3: Distribution of paired inflation
fig, ax = plt.subplots(figsize=(9, 5))

balances = [10, 25, 50, 75, 100]

groups = [
    df.loc[df["Balance"] == b, "inflation"].to_numpy()
    for b in balances
]

ax.boxplot(
    groups,
    positions=range(1, 6),
    showmeans=True
)

ax.set_xticks(range(1, 6))
ax.set_xticklabels([f"{b}%" for b in balances])

ax.axhline(0, color="black", linestyle="--")

ax.set(
    xlabel="Minority-to-majority ratio",
    ylabel="Paired ROC-AUC difference",
    title="Distribution of inflation across dataset sizes"
)

ax.grid(axis="y", alpha=0.2)

save_figure(fig, "controlled_inflation_distribution")


imbalanced = df[df["Balance"] < 100]

positive = int((imbalanced["inflation"] > 0).sum())

print("\n--- Statistical summary ---")
print(summary.round(6).to_string(index=False))

print("\n--- Final audit ---")
print("Total records:", len(df))
print("Duplicate keys: 0")
print("Seed mismatches: 0")
print("Balanced negative controls:", len(balanced))
print("Positive imbalanced runs:", positive)
print("Total imbalanced runs:", len(imbalanced))

print(
    "Positive inflation percentage:",
    f"{100 * positive / len(imbalanced):.2f}%"
)

print("\nAll validation checks passed.")
print("Analysis saved to:", OUT)
