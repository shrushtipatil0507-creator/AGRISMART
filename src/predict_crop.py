import math
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "models" / "crop_recommendation_model.joblib"
FEATURES = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]


def load_crop_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Crop model not found: {MODEL_PATH}")
    return joblib.load(MODEL_PATH)


def _to_input_frame(values):
    """Validate the 7 input values and return them as a one-row DataFrame."""
    if values is None or len(values) != len(FEATURES):
        raise ValueError("Exactly 7 input values are required.")
    try:
        numeric_values = [float(value) for value in values]
    except (TypeError, ValueError) as exc:
        raise ValueError("All input values must be numeric.") from exc
    if not all(math.isfinite(value) for value in numeric_values):
        raise ValueError("Input values must be finite numbers.")
    return pd.DataFrame([numeric_values], columns=FEATURES)


def predict_crop(values):
    input_data = _to_input_frame(values)
    model = load_crop_model()
    return str(model.predict(input_data)[0])


def predict_crop_top_k(values, k=3, model=None):
    """Return the k most likely crops with the model's score for each.

    For the Random Forest, the score is the share of trees that voted for the
    crop. It shows how strongly the model prefers each option; it is not a
    calibrated probability that the crop will succeed in the field.
    """
    if not isinstance(k, int) or k < 1:
        raise ValueError("k must be a positive whole number.")
    input_data = _to_input_frame(values)
    if model is None:
        model = load_crop_model()
    scores = model.predict_proba(input_data)[0]
    best = np.argsort(scores)[::-1][:k]
    return [
        {"crop": str(model.classes_[index]), "score": float(scores[index])}
        for index in best
    ]
