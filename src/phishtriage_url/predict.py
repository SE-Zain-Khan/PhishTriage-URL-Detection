"""Predict from a complete JSON dictionary of Set 1 feature values."""

import argparse
import json

import joblib
import pandas as pd

from .config import MODEL_PATH
from .feature_columns import FEATURES, LABEL_MAPPING


def predict_features(feature_values: dict) -> dict:
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found at {MODEL_PATH}. Run the training command first."
        )

    missing = [name for name in FEATURES if name not in feature_values]
    if missing:
        raise ValueError(f"Missing required feature values: {missing}")

    row = {name: float(feature_values[name]) for name in FEATURES}
    X_one = pd.DataFrame([row], columns=FEATURES)

    bundle = joblib.load(MODEL_PATH)
    if bundle["features"] != FEATURES:
        raise ValueError("Saved model feature order does not match this code.")

    model = bundle["model"]
    label = int(model.predict(X_one)[0])
    probabilities = model.predict_proba(X_one)[0]
    probability_by_label = {
        int(class_label): float(probability)
        for class_label, probability in zip(model.classes_, probabilities)
    }
    return {
        "label": label,
        "prediction": LABEL_MAPPING[label],
        "phishing_probability": probability_by_label.get(0, 0.0),
        "legitimate_probability": probability_by_label.get(1, 0.0),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--features-json",
        required=True,
        help="Path to a JSON object containing all 18 numeric feature values.",
    )
    args = parser.parse_args()
    with open(args.features_json, "r", encoding="utf-8") as file:
        features = json.load(file)
    print(json.dumps(predict_features(features), indent=2))


if __name__ == "__main__":
    main()
