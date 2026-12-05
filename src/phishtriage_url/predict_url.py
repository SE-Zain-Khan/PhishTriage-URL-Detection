"""Predict phishing/legitimate from a raw URL without visiting the site."""

import argparse
import json

import joblib
import pandas as pd

from .config import PROJECT_ROOT
from .feature_columns import FEATURES, LABEL_MAPPING
from .url_feature_extractor import extract_url_features

MODEL_PATH = PROJECT_ROOT / "models" / "random_forest_url_set1_raw_psl.joblib"


def predict_url(url: str) -> dict:
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Raw-URL model not found: {MODEL_PATH}. "
            "Run `python -m phishtriage_url.train_raw_url` first."
        )

    features = extract_url_features(url)
    bundle = joblib.load(MODEL_PATH)
    if bundle["features"] != FEATURES:
        raise ValueError("Model and extractor feature order do not match.")

    X_one = pd.DataFrame([features], columns=FEATURES)
    model = bundle["model"]
    label = int(model.predict(X_one)[0])
    probabilities = model.predict_proba(X_one)[0]
    probability_by_class = {
        int(class_label): float(probability)
        for class_label, probability in zip(model.classes_, probabilities)
    }
    return {
        "url": url,
        "label": label,
        "prediction": LABEL_MAPPING[label],
        "phishing_probability": probability_by_class.get(0, 0.0),
        "legitimate_probability": probability_by_class.get(1, 0.0),
        "extracted_features": features,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Classify a URL using the PhishTriage Random Forest."
    )
    parser.add_argument("--url", required=True, help="Raw URL to classify")
    args = parser.parse_args()
    print(json.dumps(predict_url(args.url), indent=2))


if __name__ == "__main__":
    main()
