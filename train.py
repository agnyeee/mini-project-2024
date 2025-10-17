from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Any

import joblib
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


def build_pipeline(c_value: float, max_iter: int) -> Pipeline:
    return Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(C=c_value, max_iter=max_iter, n_jobs=None, solver="lbfgs", multi_class="auto")),
    ])


def train_and_evaluate(random_state: int, test_size: float, c_value: float, max_iter: int, output_dir: Path) -> Dict[str, Any]:
    iris = load_iris()
    X = iris.data
    y = iris.target

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    pipeline = build_pipeline(c_value=c_value, max_iter=max_iter)
    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)

    report_text = classification_report(y_test, y_pred, output_dict=False)
    report_dict = classification_report(y_test, y_pred, output_dict=True)
    conf_mat = confusion_matrix(y_test, y_pred).tolist()

    output_dir.mkdir(parents=True, exist_ok=True)

    model_path = output_dir / "iris_model.joblib"
    metrics_path = output_dir / "metrics.json"
    metadata_path = output_dir / "metadata.json"

    joblib.dump(pipeline, model_path)

    metrics: Dict[str, Any] = {
        "accuracy": accuracy,
        "classification_report": report_dict,
        "confusion_matrix": conf_mat,
        "test_size": test_size,
        "random_state": random_state,
        "c_value": c_value,
        "max_iter": max_iter,
    }
    metrics_path.write_text(json.dumps(metrics, indent=2))

    metadata: Dict[str, Any] = {
        "dataset": "iris",
        "n_features": X.shape[1],
        "feature_names": ["sepal length (cm)", "sepal width (cm)", "petal length (cm)", "petal width (cm)"],
        "target_names": iris.target_names.tolist(),
        "model_artifact": str(model_path),
        "metrics_artifact": str(metrics_path),
    }
    metadata_path.write_text(json.dumps(metadata, indent=2))

    print(f"Model saved to: {model_path}")
    print(f"Accuracy: {accuracy:.4f}")
    print("Classification report:\n" + report_text)

    return {
        "model_path": str(model_path),
        "metrics_path": str(metrics_path),
        "metadata_path": str(metadata_path),
        "accuracy": accuracy,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a LogisticRegression classifier on the Iris dataset.")
    parser.add_argument("--random-state", type=int, default=42, help="Random seed for train/test split")
    parser.add_argument("--test-size", type=float, default=0.2, help="Fraction of data for test set")
    parser.add_argument("--c", type=float, default=1.0, help="Inverse regularization strength for LogisticRegression")
    parser.add_argument("--max-iter", type=int, default=1000, help="Max iterations for LogisticRegression")
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts"), help="Directory to write model and metrics")
    args = parser.parse_args()

    train_and_evaluate(
        random_state=args.random_state,
        test_size=args.test_size,
        c_value=args.c,
        max_iter=args.max_iter,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()
