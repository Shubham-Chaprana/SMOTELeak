import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, roc_auc_score
from imblearn.over_sampling import SMOTE

from generate_data import generate_data


def evaluate(X_train, X_test, y_train, y_test):

    model = SVC(
        kernel="rbf",
        C=50,
        gamma=500
    )

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    scores = model.decision_function(X_test)

    return {
        "accuracy": accuracy_score(y_test, predictions),
        "auc": roc_auc_score(y_test, scores)
    }


def compare_pipelines(seed=42):

    X, y = generate_data(seed=seed)

    # Split original data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=seed,
        stratify=y
    )

    # Pipeline A: Baseline
    baseline = evaluate(
        X_train, X_test,
        y_train, y_test
    )

    # Pipeline B: Correct SMOTE
    smote = SMOTE(random_state=seed, k_neighbors=5)

    X_train_smote, y_train_smote = smote.fit_resample(
        X_train, y_train
    )

    correct = evaluate(
        X_train_smote, X_test,
        y_train_smote, y_test
    )

    # Pipeline C: Incorrect SMOTE
    X_resampled, y_resampled = smote.fit_resample(X, y)

    X_bad_train, X_bad_test, y_bad_train, y_bad_test = (
        train_test_split(
            X_resampled, y_resampled,
            test_size=0.2,
            random_state=seed,
            stratify=y_resampled
        )
    )

    incorrect = evaluate(
        X_bad_train, X_bad_test,
        y_bad_train, y_bad_test
    )

    return {
        "baseline": baseline,
        "correct_smote": correct,
        "incorrect_smote": incorrect
    }


if __name__ == "__main__":

    results = compare_pipelines()

    print(f"{'Pipeline':<20} {'Accuracy':>10} {'ROC-AUC':>10}")
    print("-" * 42)

    for name, metrics in results.items():
        print(
            f"{name:<20}"
            f"{metrics['accuracy']:>10.4f}"
            f"{metrics['auc']:>10.4f}"
        )

    inflation = (
        results["incorrect_smote"]["auc"]
        - results["correct_smote"]["auc"]
    )

    print(f"\nApparent AUC inflation: {inflation:+.4f}")
