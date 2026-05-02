"""
src/predict.py — Inference wrapper for the trained SVM deduplication model.

Design principles:
  - Model and metadata are loaded ONCE at startup (not per-request).
  - The decision threshold used here is the tuned threshold from training,
    stored in training_metadata.json — not the arbitrary default of 0.5.
  - The predictor applies the same normalization and feature extraction
    used during training to guarantee consistency.
"""

import json
import pathlib

import numpy as np
import joblib

from src.features import extract_features, FEATURE_NAMES

MODEL_PATH = pathlib.Path("models/svm_model.pkl")
META_PATH  = pathlib.Path("models/training_metadata.json")


class DuplicatePredictor:
    """
    Stateless predictor wrapping the trained sklearn Pipeline.

    Why load metadata alongside the model?
      The tuned classification threshold (from train.py) is not part of the
      sklearn model object — it's an external decision we made based on
      validation-set performance. Storing it in JSON makes it auditable and
      independent from the model binary.
    """

    def __init__(
        self,
        model_path: pathlib.Path = MODEL_PATH,
        meta_path: pathlib.Path = META_PATH,
    ):
        if not model_path.exists():
            raise FileNotFoundError(
                f"Model not found at {model_path}. "
                "Run 'python -m src.train' first."
            )
        self.pipeline = joblib.load(model_path)

        # Load the tuned threshold. Fall back to 0.5 if metadata is missing
        # (e.g., during development) and warn the user.
        if meta_path.exists():
            meta = json.loads(meta_path.read_text())
            self.threshold = float(meta.get("threshold", 0.5))
            self.training_metadata = meta
        else:
            self.threshold = 0.5
            self.training_metadata = {}
            print(
                f"WARNING: {meta_path} not found. "
                "Using default threshold=0.5 — this may not be optimal."
            )

    def predict(self, record_a: dict, record_b: dict) -> dict:
        """
        Compare two person records and return a duplicate prediction.

        Args:
            record_a, record_b: dicts with keys
                full_name, date_of_birth, identifier, address

        Returns:
            {
              is_duplicate: bool,
              duplicate_probability: float (0–1),
              threshold_used: float,
              features: {feature_name: value, ...}
            }
        """
        # Feature extraction normalizes internally — no need to pre-normalize
        features = extract_features(record_a, record_b)
        X = np.array(features, dtype=np.float32).reshape(1, -1)

        # predict_proba returns [P(class=0), P(class=1)]
        proba = float(self.pipeline.predict_proba(X)[0][1])

        # Apply the tuned threshold (may differ from 0.5)
        is_duplicate = proba >= self.threshold

        return {
            "is_duplicate":          bool(is_duplicate),
            "duplicate_probability": round(proba, 4),
            "threshold_used":        round(self.threshold, 4),
            "features":              dict(zip(FEATURE_NAMES, [round(f, 4) for f in features])),
        }
