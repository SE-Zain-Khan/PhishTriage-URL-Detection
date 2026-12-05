"""Train/evaluate a Random Forest whose inputs are extracted from raw URLs."""

import json

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import StratifiedGroupKFold

from .config import PROJECT_ROOT, REPORTS_DIR
from .feature_columns import DOMAIN, FEATURES, LABEL, LABEL_MAPPING, URL
from .prepare_raw_url_data import prepare_raw_url_dataset

RAW_MODEL_PATH = PROJECT_ROOT / "models" / "random_forest_url_set1_raw_psl.joblib"


def main() -> None:
    data = prepare_raw_url_dataset()
    X = data[FEATURES].copy()
    y = data[LABEL].copy()
    groups = data[DOMAIN].astype(str)

    # Hold out one domain-grouped fold for evaluation.
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    development_idx, test_idx = next(splitter.split(X, y, groups=groups))
    X_train, X_test = X.iloc[development_idx], X.iloc[test_idx]
    y_train, y_test = y.iloc[development_idx], y.iloc[test_idx]
    train_domains = set(groups.iloc[development_idx])
    test_domains = set(groups.iloc[test_idx])
    if not train_domains.isdisjoint(test_domains):
        raise AssertionError("Domain overlap found in the holdout split.")
    if set(y_train.unique()) != {0, 1} or set(y_test.unique()) != {0, 1}:
        raise ValueError("A split is missing a class; change random_state.")

    model = RandomForestClassifier(
        n_estimators=300,
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    cm = confusion_matrix(y_test, predictions, labels=[0, 1])
    report = classification_report(
        y_test,
        predictions,
        labels=[0, 1],
        target_names=["Phishing (0)", "Legitimate (1)"],
        zero_division=0,
        output_dict=True,
    )
    metrics = {
        "accuracy": float(accuracy_score(y_test, predictions)),
        "confusion_matrix_class_order": ["phishing (0)", "legitimate (1)"],
        "confusion_matrix": cm.tolist(),
        "classification_report": report,
        "training_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "all_rows": int(len(X)),
        "model": "RandomForestClassifier",
        "n_estimators": 300,
        "feature_source": "url_feature_extractor.extract_url_features with bundled PSL",
    }

    print("Held-out domain-fold accuracy:", round(metrics["accuracy"], 4))
    print("Confusion matrix (rows actual, columns predicted; order 0, 1):")
    print(cm)
    print(classification_report(
        y_test,
        predictions,
        labels=[0, 1],
        target_names=["Phishing (0)", "Legitimate (1)"],
        zero_division=0,
    ))

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (REPORTS_DIR / "raw_url_psl_evaluation_metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )
    importance = pd.Series(
        model.feature_importances_, index=FEATURES, name="importance"
    ).sort_values(ascending=False)
    importance.to_csv(REPORTS_DIR / "raw_url_psl_feature_importance.csv", header=True)

    # Final deployment model learns from all clean raw-URL feature rows.
    final_model = RandomForestClassifier(
        n_estimators=300, random_state=42, n_jobs=-1
    )
    final_model.fit(X, y)
    RAW_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "model": final_model,
            "features": FEATURES,
            "label_mapping": LABEL_MAPPING,
            "training_rows": int(len(X)),
            "feature_source": "url_feature_extractor.extract_url_features with bundled PSL",
            "feature_extractor_version": "set1-psl-v2",
            "holdout_metrics": metrics,
        },
        RAW_MODEL_PATH,
    )
    print(f"Raw-URL model saved: {RAW_MODEL_PATH}")


if __name__ == "__main__":
    main()
