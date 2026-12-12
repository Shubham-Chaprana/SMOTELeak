import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path


def generate_data(n_majority=500, n_minority=50, seed=42):
    rng = np.random.default_rng(seed)

    X_majority = rng.uniform(-1, 1, (n_majority, 2))
    X_minority = rng.uniform(-1, 1, (n_minority, 2))

    X = np.vstack((X_majority, X_minority))

    y = np.concatenate((
        np.zeros(n_majority, dtype=int),
        np.ones(n_minority, dtype=int)
    ))

    return X, y


if __name__ == "__main__":
    X, y = generate_data()

    print("Dataset shape:", X.shape)
    print("Labels shape:", y.shape)
    print("Class distribution:", np.bincount(y))

    plt.figure(figsize=(8, 6))

    plt.scatter(
        X[y == 0, 0], X[y == 0, 1],
        label="Majority class", alpha=0.5
    )

    plt.scatter(
        X[y == 1, 0], X[y == 1, 1],
        label="Minority class", alpha=0.8
    )

    plt.xlabel("Feature 1")
    plt.ylabel("Feature 2")
    plt.title("Synthetic Dataset — 10:1 Class Imbalance")
    plt.legend()
    plt.tight_layout()

    output = Path(__file__).resolve().parents[1] / "figures"
    output.mkdir(exist_ok=True)

    plt.savefig(output / "synthetic_dataset.png", dpi=300)
    plt.show()
