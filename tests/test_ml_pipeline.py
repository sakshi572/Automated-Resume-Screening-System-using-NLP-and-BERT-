"""Smoke tests for ml/preprocess.py and ml/train.py using temporary data only.

These tests never write to models/ or invent real Resume.csv metrics.
"""

from pathlib import Path

import pandas as pd
import pytest

from ml.evaluate import evaluate_saved_model
from ml.preprocess import clean_resume_text, preprocess_dataframe, run_preprocessing
from ml.train import train_and_select_model


def test_clean_resume_preserves_tech_terms_and_removes_noise() -> None:
    raw = (
        "<div>Senior Developer &amp; Architect</div> "
        "Email: test.user@example.com Phone: +91 98765-43210 "
        "Site: https://example.com/portfolio www.github.com/dev "
        "Skills: C++, C#, .NET, Node.js, CI/CD,   Python!!!"
    )
    cleaned = clean_resume_text(raw)
    assert "<div>" not in cleaned
    assert "&amp;" not in cleaned
    assert "test.user@example.com" not in cleaned
    assert "98765" not in cleaned
    assert "https://example.com" not in cleaned
    assert "www.github.com" not in cleaned
    assert "C++" in cleaned
    assert "C#" in cleaned
    assert ".NET" in cleaned
    assert "Node.js" in cleaned
    assert "CI/CD" in cleaned
    assert "Python" in cleaned
    assert "  " not in cleaned


def test_preprocess_removes_empty_and_duplicates() -> None:
    df = pd.DataFrame(
        {
            "Category": ["IT", "IT", "HR", "", "HR", "IT"],
            "Resume_str": [
                "Python C++ developer with SQL",
                "Python C++ developer with SQL",
                "<b>Recruiter</b> hiring talent",
                "Should be dropped empty category",
                "   ",
                "Recruiter hiring talent",
            ],
        }
    )
    cleaned, stats = preprocess_dataframe(df)
    assert stats["raw_rows"] == 6
    assert stats["empty_removed"] == 2
    assert stats["duplicates_removed"] == 2
    assert stats["final_rows"] == 2
    assert len(cleaned) == 2


def test_missing_resume_csv_gives_clear_message(tmp_path: Path) -> None:
    missing = tmp_path / "does_not_exist.csv"
    with pytest.raises(FileNotFoundError) as exc_info:
        run_preprocessing(missing, tmp_path / "out.csv")
    msg = str(exc_info.value)
    assert "kaggle" in msg.lower()
    assert "Resume.csv" in msg


def test_train_and_evaluate_smoke(tmp_path: Path) -> None:
    rows = []
    for i in range(12):
        rows.append(
            {
                "Category": "SOFTWARE",
                "Clean_Resume": f"Python C++ FastAPI Docker SQL backend API engineering project {i}",
            }
        )
        rows.append(
            {
                "Category": "FINANCE",
                "Clean_Resume": f"Accounting audit GAAP taxation financial ledger reconciliation report {i}",
            }
        )
    data_path = tmp_path / "cleaned.csv"
    model_path = tmp_path / "category.joblib"
    metrics_path = tmp_path / "metrics.json"
    cm_path = tmp_path / "cm.png"
    pd.DataFrame(rows).to_csv(data_path, index=False)

    metrics = train_and_select_model(
        data_path=data_path,
        model_path=model_path,
        metrics_path=metrics_path,
        cm_path=cm_path,
        test_size=0.25,
        n_splits=3,
        seed=42,
    )
    assert model_path.exists()
    assert metrics_path.exists()
    assert cm_path.exists()
    assert set(metrics["cv_comparison"].keys()) == {
        "Logistic Regression",
        "Linear SVM",
        "Naive Bayes",
    }
    assert metrics["best_model"] in metrics["cv_comparison"]

    eval_metrics = evaluate_saved_model(
        data_path=data_path,
        model_path=model_path,
        metrics_path=metrics_path,
        cm_path=cm_path,
        test_size=0.25,
        seed=42,
    )
    assert 0.0 <= eval_metrics["accuracy"] <= 1.0
