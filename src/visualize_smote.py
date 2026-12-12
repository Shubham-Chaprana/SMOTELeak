import numpy as np
import matplotlib.pyplot as plt
from imblearn.over_sampling import SMOTE
from pathlib import Path
from generate_data import generate_data


X, y = generate_data()

# Apply SMOTE
smote = SMOTE(random_state=42, k_neighbors=5)
X_resampled, y_resampled = smote.fit_resample(X, y)

# Extract newly generated samples
X_synthetic = X_resampled[len(X):]

print("Before SMOTE:", np.bincount(y))
print("After SMOTE:", np.bincount(y_resampled))
print("Synthetic samples:", len(X_synthetic))

# Visualisation
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

for ax in axes:
    ax.scatter(
        X[y == 0, 0], X[y == 0, 1],
        label="Majority", alpha=0.4, color="steelblue"
    )
    ax.scatter(
        X[y == 1, 0], X[y == 1, 1],
        label="Original minority", color="darkorange"
    )
    ax.set_xlabel("Feature 1")
    ax.set_ylabel("Feature 2")
    ax.set_xlim(-1.05, 1.05)
    ax.set_ylim(-1.05, 1.05)

axes[0].set_title("Before SMOTE (10:1)")

axes[1].scatter(
    X_synthetic[:, 0], X_synthetic[:, 1],
    label="Synthetic minority", alpha=0.5,
    color="seagreen", s=15
)

axes[1].set_title("After SMOTE (1:1)")

for ax in axes:
    ax.legend()

plt.tight_layout()

output = Path(__file__).resolve().parents[1] / "figures"
output.mkdir(exist_ok=True)

plt.savefig(output / "smote_comparison.png", dpi=300)
plt.show()
