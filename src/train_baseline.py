import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, roc_auc_score

from generate_data import generate_data


def main():
    X, y = generate_data()

    # Split the original dataset
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    # Initialise the classifier
    model = SVC(
        kernel="rbf",
        C=50,
        gamma=500
    )

    # Train the model
    model.fit(X_train, y_train)

    # Predict classes
    y_pred = model.predict(X_test)

    # Obtain continuous decision scores
    y_scores = model.decision_function(X_test)

    # Evaluate performance
    accuracy = accuracy_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_scores)

    print("Training distribution:", np.bincount(y_train))
    print("Test distribution:", np.bincount(y_test))

    print(f"Accuracy: {accuracy:.4f}")
    print(f"ROC-AUC: {auc:.4f}")


if __name__ == "__main__":
    main()
