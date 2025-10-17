from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List

import joblib
import numpy as np


def load_target_names(metadata_path: Path) -> List[str] | None:
    if metadata_path.exists():
        try:
            data = json.loads(metadata_path.read_text())
            names = data.get("target_names")
            if isinstance(names, list):
                return [str(n) for n in names]
        except Exception:
            return None
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description="Run inference with a trained Iris model.")
    parser.add_argument("--model-path", type=Path, default=Path("artifacts/iris_model.joblib"), help="Path to model artifact")
    parser.add_argument("--metadata-path", type=Path, default=Path("artifacts/metadata.json"), help="Path to metadata JSON")
    parser.add_argument(
        "--features",
        type=float,
        nargs=4,
        metavar=("sepal_length", "sepal_width", "petal_length", "petal_width"),
        help="Four numeric features for a single Iris sample",
        required=True,
    )
    args = parser.parse_args()

    model = joblib.load(args.model_path)
    X = np.array([args.features], dtype=float)

    y_pred = model.predict(X)[0]
    names = load_target_names(args.metadata_path)

    try:
        y_proba = model.predict_proba(X)[0]
    except Exception:
        y_proba = None

    if names and int(y_pred) < len(names):
        label = names[int(y_pred)]
    else:
        label = str(int(y_pred))

    print(f"Predicted class: {label}")
    if y_proba is not None:
        if names and len(names) == len(y_proba):
            pairs = ", ".join(f"{n}: {p:.3f}" for n, p in zip(names, y_proba))
        else:
            pairs = ", ".join(f"class_{i}: {p:.3f}" for i, p in enumerate(y_proba))
        print(f"Probabilities: {pairs}")


if __name__ == "__main__":
    main()
