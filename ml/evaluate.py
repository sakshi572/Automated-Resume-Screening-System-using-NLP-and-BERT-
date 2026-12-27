"""Re-evaluate the saved category classifier on the exact held-out test split."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backend.config import (
    CATEGORY_MODEL_PATH,
    CONFUSION_MATRIX_PATH,
    METRICS_PATH,
    PROCESSED_DATA_PATH,
    RANDOM_SEED,
)
from ml.train import save_confusion_matrix_plot


def evaluate_saved_model(
    data_path: Path = PROCESSED_DATA_PATH,
    model_path: Path = CATEGORY_MODEL_PATH,
    metrics_path: Path = METRICS_PATH,
    cm_path: Path = CONFUSION_MATRIX_PATH,
    test_size: float = 0.2,
    seed: int = RANDOM_SEED,
    save_plot: bool = False,
) -> dict[str, float]:
    if not model_path.exists():
        raise FileNotFoundError(
            f"Trained model not found at {model_path}. Run `python ml/train.py` first."
        )
    if not data_path.exists():
        raise FileNotFoundError(
            f"Processed dataset not found at {data_path}. Run `python ml/preprocess.py` first."
        )

    pipeline = joblib.load(model_path)
    df = pd.read_csv(data_path)
    df = df.dropna(subset=["Clean_Resume", "Category"]).copy()
    df["Clean_Resume"] = df["Clean_Resume"].astype(str).str.strip()
    df["Category"] = df["Category"].astype(str).str.strip()
    df = df[(df["Clean_Resume"] != "") & (df["Category"] != "")].reset_index(drop=True)

    counts = df["Category"].value_counts()
    df = df[df["Category"].isin(counts[counts >= 2].index)].reset_index(drop=True)

    _, X_test, _, y_test = train_test_split(
        df["Clean_Resume"].values,
        df["Category"].values,
        test_size=test_size,
        stratify=df["Category"].values,
        random_state=seed,
    )

    y_pred = pipeline.predict(X_test)
    acc = float(accuracy_score(y_test, y_pred))
    macro_f1 = float(f1_score(y_test, y_pred, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(y_test, y_pred, average="weighted", zero_division=0))

    print(f"Model: {model_path}")
    print(f"Test rows: {len(X_test)}")
    print(f"Accuracy:    {acc:.4f}")
    print(f"Macro F1:    {macro_f1:.4f}")
    print(f"Weighted F1: {weighted_f1:.4f}\n")
    print(classification_report(y_test, y_pred, zero_division=0))

    if save_plot:
        labels = sorted(np.unique(df["Category"].values).tolist())
        save_confusion_matrix_plot(
            y_test,
            y_pred,
            labels=labels,
            output_path=cm_path,
            title=f"Evaluation Confusion Matrix (Accuracy: {acc:.2%})",
        )
        print(f"Saved confusion matrix to: {cm_path}")

    if metrics_path.exists():
        meta = json.loads(metrics_path.read_text(encoding="utf-8"))
        print(f"Logged best_model in metrics.json: {meta.get('best_model')}")

    return {"accuracy": acc, "macro_f1": macro_f1, "weighted_f1": weighted_f1}


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate saved category.joblib model.")
    parser.add_argument("--data", type=Path, default=PROCESSED_DATA_PATH)
    parser.add_argument("--model", type=Path, default=CATEGORY_MODEL_PATH)
    parser.add_argument("--save-plot", action="store_true")
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    args = parser.parse_args()

    try:
        evaluate_saved_model(
            data_path=args.data,
            model_path=args.model,
            test_size=args.test_size,
            seed=args.seed,
            save_plot=args.save_plot,
        )
    except Exception as exc:
        print(f"Evaluation failed: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
