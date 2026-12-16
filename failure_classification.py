"""
Industrial Failure Classification on the AI4I 2020 dataset.

Companion code for:
  Rind, Bhatti, Pathan & Hyder (2026), "A Comparative Analysis of Machine
  Learning Techniques for Industrial Failure Classification",
  Journal of Magnetism and Its Applications, 6(2), 281-295.
  https://www.jourmag.org/index.php/jma/article/view/177

Compares seven classifiers on two tasks:
  1. Binary:     Machine failure (0/1)
  2. Multiclass: Failure Type (TWF, HDF, PWF, OSF, RNF, No Failure)

Usage:
    python failure_classification.py --data ai4i2020.csv
"""

import argparse

import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

FEATURES = [
    "Type",
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
]

MODELS = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=300, random_state=42),
    "Gradient Boosting": GradientBoostingClassifier(random_state=42),
    "SVM": SVC(),
    "KNN": KNeighborsClassifier(),
    "Naive Bayes": GaussianNB(),
}


def load_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["Type"] = LabelEncoder().fit_transform(df["Type"].astype(str))
    return df


def run_task(X, y, task_name: str) -> pd.DataFrame:
    """Train every model on one target and return a results table."""
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    scaler = StandardScaler().fit(X_train)
    X_train_s, X_test_s = scaler.transform(X_train), scaler.transform(X_test)

    rows = []
    for name, model in MODELS.items():
        # Tree-based models do not need scaled features.
        if name in ("Decision Tree", "Random Forest", "Gradient Boosting", "Naive Bayes"):
            model.fit(X_train, y_train)
            pred = model.predict(X_test)
        else:
            model.fit(X_train_s, y_train)
            pred = model.predict(X_test_s)
        rows.append(
            {
                "Model": name,
                "Accuracy": accuracy_score(y_test, pred),
                "Macro-F1": f1_score(y_test, pred, average="macro"),
            }
        )
    results = pd.DataFrame(rows).sort_values("Macro-F1", ascending=False)
    print(f"\n=== {task_name} ===")
    print(results.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="ai4i2020.csv", help="Path to ai4i2020.csv")
    args = parser.parse_args()

    df = load_data(args.data)
    X = df[FEATURES]

    # Task 1: binary machine failure.
    run_task(X, df["Machine failure"], "Binary: Machine failure")

    # Task 2: multiclass failure type.
    y_multi = LabelEncoder().fit_transform(df["Failure Type"].astype(str))
    run_task(X, y_multi, "Multiclass: Failure Type")

    print(
        "\nPaper reference: Random Forest achieved 98.70% accuracy and 89.18% "
        "macro-F1 on the binary task, and 57.26% macro-F1 on the multiclass task."
    )


if __name__ == "__main__":
    main()
