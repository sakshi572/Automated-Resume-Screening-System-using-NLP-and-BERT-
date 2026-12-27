"""Train and compare resume category classifiers using leak-free pipelines.

Methodology (easy to defend in a viva):
1. Stratified train/test split with a fixed seed (random_state=42).
2. Compare three classifiers inside scikit-learn Pipelines (so TF-IDF is fit
   ONLY on each CV training fold — preventing data leakage):
     - Logistic Regression
     - Linear SVM (LinearSVC)
     - Multinomial Naive Bayes
3. Select the best model using Stratified K-Fold cross-validation macro F1
   on the training set only.
4. Refit the winning pipeline on the full training set and evaluate it ONCE
   on the held-out test set.
5. Save:
     - models/category.joblib
     - models/metrics.json
     - models/confusion_matrix.png
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import matplotlib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backend.config import (
    CATEGORY_MODEL_PATH,
    CONFUSION_MATRIX_PATH,
    METRICS_PATH,
    PROCESSED_DATA_PATH,
    RANDOM_SEED,
    RAW_DATA_PATH,
)
from ml.preprocess import run_preprocessing

# Custom token pattern keeps tech tokens like C++, C#, .NET, Node.js, CI/CD
TECH_TOKEN_PATTERN = r"(?u)(?:\.[A-Za-z][A-Za-z0-9]*|[A-Za-z][A-Za-z0-9]*\+\+|[A-Za-z][A-Za-z0-9]*#|[A-Za-z0-9]+(?:[/.\-][A-Za-z0-9]+)+|\b\w+\b)"


def build_candidate_pipelines(seed: int = RANDOM_SEED) -> dict[str, Pipeline]:
    """Create TF-IDF + classifier pipelines for fair CV comparison."""
    def make_vectorizer() -> TfidfVectorizer:
        return TfidfVectorizer(
            lowercase=True,
            stop_words="english",
            ngram_range=(1, 2),
            min_df=2,
            max_features=20000,
            sublinear_tf=True,
            token_pattern=TECH_TOKEN_PATTERN,
        )

    return {
        "Logistic Regression": Pipeline(
            [
                ("tfidf", make_vectorizer()),
                (
                    "clf",
                    LogisticRegression(
                        max_iter=1000,
                        class_weight="balanced",
                        random_state=seed,
                    ),
                ),
            ]
        ),
        "Linear SVM": Pipeline(
            [
                ("tfidf", make_vectorizer()),
                (
                    "clf",
                    LinearSVC(
                        class_weight="balanced",
                        random_state=seed,
                    ),
                ),
            ]
        ),
        "Naive Bayes": Pipeline(
            [
                ("tfidf", make_vectorizer()),
                ("clf", MultinomialNB(alpha=0.5)),
            ]
        ),
    }


def save_confusion_matrix_plot(
    y_true: np.ndarray | pd.Series,
    y_pred: np.ndarray,
    labels: list[str],
    output_path: Path,
    title: str = "Resume Category Confusion Matrix (Held-out Test Set)",
) -> None:
    """Render and save a clean confusion matrix PNG."""
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    size = max(8, min(18, len(labels) * 0.65))
    fig, ax = plt.subplots(figsize=(size, size * 0.85))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=labels)
    disp.plot(ax=ax, cmap="Blues", xticks_rotation=60, colorbar=True, values_format="d")
    ax.set_title(title, fontsize=13, pad=14)
    ax.set_xlabel("Predicted Category", fontsize=11)
    ax.set_ylabel("True Category", fontsize=11)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def train_and_select_model(
    data_path: Path = PROCESSED_DATA_PATH,
    model_path: Path = CATEGORY_MODEL_PATH,
    metrics_path: Path = METRICS_PATH,
    cm_path: Path = CONFUSION_MATRIX_PATH,
    test_size: float = 0.2,
    n_splits: int = 5,
    seed: int = RANDOM_SEED,
) -> dict[str, Any]:
    """Run stratified split, CV comparison, single test eval, and save artifacts."""
    df = pd.read_csv(data_path)
    if "Clean_Resume" not in df.columns or "Category" not in df.columns:
        raise ValueError("Processed CSV must contain Clean_Resume and Category columns.")

    df = df.dropna(subset=["Clean_Resume", "Category"]).copy()
    df["Clean_Resume"] = df["Clean_Resume"].astype(str).str.strip()
    df["Category"] = df["Category"].astype(str).str.strip()
    df = df[(df["Clean_Resume"] != "") & (df["Category"] != "")].reset_index(drop=True)

    # Filter classes that have fewer than 2 samples (cannot be stratified)
    counts = df["Category"].value_counts()
    valid_classes = counts[counts >= 2].index
    dropped_classes = sorted(set(counts.index) - set(valid_classes))
    if dropped_classes:
        print(f"Warning: dropping classes with <2 samples: {dropped_classes}")
        df = df[df["Category"].isin(valid_classes)].reset_index(drop=True)

    X = df["Clean_Resume"].values
    y = df["Category"].values

    # 1. Stratified train / test split with fixed seed
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=seed
    )

    # Determine safe number of CV folds based on smallest class in train set
    min_train_count = int(pd.Series(y_train).value_counts().min())
    effective_splits = max(2, min(n_splits, min_train_count))
    if effective_splits < n_splits:
        print(
            f"Note: using {effective_splits}-fold CV instead of {n_splits}-fold "
            f"because smallest training class has {min_train_count} samples."
        )

    cv = StratifiedKFold(n_splits=effective_splits, shuffle=True, random_state=seed)
    pipelines = build_candidate_pipelines(seed=seed)

    # Adjust min_df=1 only for tiny smoke-test datasets
    if len(X_train) < 30:
        for pipe in pipelines.values():
            pipe.named_steps["tfidf"].set_params(min_df=1)

    # 2. Cross-validation comparison on training set ONLY
    cv_results: dict[str, dict[str, float]] = {}
    for name, pipeline in pipelines.items():
        scores = cross_validate(
            pipeline,
            X_train,
            y_train,
            cv=cv,
            scoring={"accuracy": "accuracy", "macro_f1": "f1_macro"},
            n_jobs=-1,
        )
        cv_results[name] = {
            "cv_accuracy_mean": round(float(scores["test_accuracy"].mean()), 4),
            "cv_accuracy_std": round(float(scores["test_accuracy"].std()), 4),
            "cv_macro_f1_mean": round(float(scores["test_macro_f1"].mean()), 4),
            "cv_macro_f1_std": round(float(scores["test_macro_f1"].std()), 4),
        }
        print(
            f"  [CV] {name:<22} | "
            f"Macro F1: {cv_results[name]['cv_macro_f1_mean']:.4f} "
            f"± {cv_results[name]['cv_macro_f1_std']:.4f} | "
            f"Acc: {cv_results[name]['cv_accuracy_mean']:.4f}"
        )

    # 3. Pick winner by CV macro F1 (tie-break by CV accuracy)
    best_name = max(
        cv_results,
        key=lambda n: (cv_results[n]["cv_macro_f1_mean"], cv_results[n]["cv_accuracy_mean"]),
    )
    best_pipeline = pipelines[best_name]
    print(f"\nSelected best model from CV: {best_name}")

    # 4. Fit winner on full training set and evaluate ONCE on held-out test set
    best_pipeline.fit(X_train, y_train)
    y_pred = best_pipeline.predict(X_test)

    labels = sorted(np.unique(y).tolist())
    test_accuracy = round(float(accuracy_score(y_test, y_pred)), 4)
    test_macro_f1 = round(float(f1_score(y_test, y_pred, average="macro", zero_division=0)), 4)
    test_weighted_f1 = round(
        float(f1_score(y_test, y_pred, average="weighted", zero_division=0)), 4
    )
    report = classification_report(y_test, y_pred, output_dict=True, zero_division=0)

    print(
        f"[Test Set — evaluated once] Accuracy: {test_accuracy:.4f} | "
        f"Macro F1: {test_macro_f1:.4f} | Weighted F1: {test_weighted_f1:.4f}"
    )

    # 5. Save model, metrics JSON, and confusion matrix image
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_pipeline, model_path)

    save_confusion_matrix_plot(
        y_test,
        y_pred,
        labels=labels,
        output_path=cm_path,
        title=f"Confusion Matrix — {best_name} (Test Accuracy: {test_accuracy:.2%})",
    )

    metrics: dict[str, Any] = {
        "trained": True,
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "best_model": best_name,
        "random_seed": seed,
        "test_size": test_size,
        "cv_folds": effective_splits,
        "dataset": {
            "total_rows": int(len(df)),
            "train_rows": int(len(X_train)),
            "test_rows": int(len(X_test)),
            "num_classes": len(labels),
            "classes": labels,
            "dropped_classes": dropped_classes,
        },
        "cv_comparison": cv_results,
        "test_metrics": {
            "accuracy": test_accuracy,
            "macro_f1": test_macro_f1,
            "weighted_f1": test_weighted_f1,
        },
        "classification_report": report,
        "note": (
            "Predicted category is shown for recruiter context only and "
            "does NOT affect the 100-point screening score."
        ),
    }

    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print(f"\nSaved artifacts:")
    print(f"  Model:            {model_path}")
    print(f"  Metrics JSON:     {metrics_path}")
    print(f"  Confusion Matrix: {cm_path}")
    return metrics


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Compare LogReg, Linear SVM, and Naive Bayes via CV and train the best model."
    )
    parser.add_argument("--data", type=Path, default=PROCESSED_DATA_PATH)
    parser.add_argument("--model-out", type=Path, default=CATEGORY_MODEL_PATH)
    parser.add_argument("--metrics-out", type=Path, default=METRICS_PATH)
    parser.add_argument("--cm-out", type=Path, default=CONFUSION_MATRIX_PATH)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    args = parser.parse_args()

    try:
        if not args.data.exists():
            print(f"Processed data not found at {args.data}. Running preprocessing first...")
            run_preprocessing(RAW_DATA_PATH, args.data)
        train_and_select_model(
            data_path=args.data,
            model_path=args.model_out,
            metrics_path=args.metrics_out,
            cm_path=args.cm_out,
            test_size=args.test_size,
            n_splits=args.folds,
            seed=args.seed,
        )
    except FileNotFoundError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"Training failed: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
