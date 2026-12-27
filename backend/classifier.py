"""Loads the optional trained resume category classifier once at startup.

Important design rule:
The predicted category is shown for recruiter context ONLY. It is NEVER used
in the 100-point candidate score.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import joblib
import numpy as np

from backend.config import CATEGORY_MODEL_PATH, METRICS_PATH

logger = logging.getLogger(__name__)


class CategoryClassifier:
    """Wrapper around models/category.joblib that degrades gracefully if untrained."""

    def __init__(
        self,
        model_path: Path = CATEGORY_MODEL_PATH,
        metrics_path: Path = METRICS_PATH,
        auto_load: bool = True,
    ) -> None:
        self.model_path = model_path
        self.metrics_path = metrics_path
        self.pipeline: Any = None
        self.model_name: str | None = None
        if auto_load:
            self.load()

    def load(self) -> bool:
        if not self.model_path.exists():
            self.pipeline = None
            logger.info(
                "Category model not found at %s (run ml/train.py after adding Resume.csv).",
                self.model_path,
            )
            return False

        try:
            self.pipeline = joblib.load(self.model_path)
            if self.metrics_path.exists():
                meta = json.loads(self.metrics_path.read_text(encoding="utf-8"))
                self.model_name = meta.get("best_model")
            logger.info("Loaded category classifier from %s", self.model_path)
            return True
        except Exception as exc:
            self.pipeline = None
            logger.warning("Failed to load category model: %s", exc)
            return False

    @property
    def is_loaded(self) -> bool:
        return self.pipeline is not None

    def predict(self, text: str) -> dict[str, Any]:
        """Predict resume category (informational only; never affects score)."""
        if self.pipeline is None or not (text or "").strip():
            return {
                "category": None,
                "confidence": None,
                "model_loaded": self.is_loaded,
            }

        try:
            label = str(self.pipeline.predict([text])[0])
            confidence: float | None = None

            if hasattr(self.pipeline, "predict_proba"):
                probs = self.pipeline.predict_proba([text])[0]
                confidence = round(float(np.max(probs)), 4)
            elif hasattr(self.pipeline, "decision_function"):
                scores = np.atleast_1d(self.pipeline.decision_function([text])[0])
                if scores.ndim == 1 and len(scores) > 1:
                    # Softmax of margins solely as a rough relative indicator
                    exp_s = np.exp(scores - np.max(scores))
                    probs = exp_s / np.sum(exp_s)
                    confidence = round(float(np.max(probs)), 4)

            return {
                "category": label,
                "confidence": confidence,
                "model_loaded": True,
            }
        except Exception as exc:
            logger.warning("Category prediction failed: %s", exc)
            return {
                "category": None,
                "confidence": None,
                "model_loaded": self.is_loaded,
            }

    def get_metrics(self) -> dict[str, Any]:
        if self.metrics_path.exists():
            try:
                return json.loads(self.metrics_path.read_text(encoding="utf-8"))
            except Exception:
                pass
        return {
            "trained": False,
            "message": (
                "No trained category model found. Download Resume.csv from Kaggle "
                "(snehaanbhawal/resume-dataset), place it at data/raw/Resume.csv, "
                "and run `python ml/preprocess.py && python ml/train.py`."
            ),
        }
