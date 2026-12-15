import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, roc_auc_score

from generate_data import generate_data


def main():
    X, y = generate_data()

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    model = SVC(
        kernel="rbf",
        C=50,
        gamma=500
    )

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    y_scores = model.decision_function(X_test)

    accuracy = accuracy_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_scores)

    print("Training distribution:", np.bincount(y_train))
    print("Test distribution:", np.bincount(y_test))

    print(f"Accuracy: {accuracy:.4f}")
    print(f"ROC-AUC: {auc:.4f}")


if __name__ == "__main__":
    main()
