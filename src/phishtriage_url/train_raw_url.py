"""Cross-validate and train a Random Forest from raw URL features."""

import json

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import StratifiedGroupKFold

from .config import PROJECT_ROOT, REPORTS_DIR
from .feature_columns import DOMAIN, FEATURES, LABEL, LABEL_MAPPING
from .prepare_raw_url_data import prepare_raw_url_dataset

RAW_MODEL_PATH = PROJECT_ROOT / "models" / "random_forest_url_set1_raw_psl.joblib"
FOLD_COUNT = 5


def main() -> None:
    data = prepare_raw_url_dataset()
    X = data[FEATURES].copy()
    y = data[LABEL].copy()
    groups = data[DOMAIN].astype(str)

    splitter = StratifiedGroupKFold(
        n_splits=FOLD_COUNT, shuffle=True, random_state=42
    )
    out_of_fold_predictions = np.empty(len(y), dtype=np.int8)
    fold_metrics = []
    fold_importances = []

    # Each fold holds out whole domains. Every row is evaluated once.
    for fold_number, (train_idx, test_idx) in enumerate(
        splitter.split(X, y, groups=groups), start=1
    ):
        train_domains = set(groups.iloc[train_idx])
        test_domains = set(groups.iloc[test_idx])
        if not train_domains.isdisjoint(test_domains):
            raise AssertionError(f"Domain overlap found in fold {fold_number}.")

        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
        if set(y_train.unique()) != {0, 1} or set(y_test.unique()) != {0, 1}:
            raise ValueError(f"Fold {fold_number} is missing a class.")

        fold_model = RandomForestClassifier(
            n_estimators=300, random_state=42, n_jobs=-1
        )
        fold_model.fit(X.iloc[train_idx], y_train)
        predictions = fold_model.predict(X.iloc[test_idx])
        out_of_fold_predictions[test_idx] = predictions
        report = classification_report(
            y_test,
            predictions,
            labels=[0, 1],
            target_names=["Phishing (0)", "Legitimate (1)"],
            zero_division=0,
            output_dict=True,
        )
        fold_metrics.append({
            "fold": fold_number,
            "accuracy": float(accuracy_score(y_test, predictions)),
            "classification_report": report,
            "confusion_matrix": confusion_matrix(
                y_test, predictions, labels=[0, 1]
            ).tolist(),
            "training_rows": int(len(train_idx)),
            "test_rows": int(len(test_idx)),
            "training_domains": int(len(train_domains)),
            "test_domains": int(len(test_domains)),
        })
        fold_importances.append(fold_model.feature_importances_)
        print(
            f"Completed fold {fold_number}/{FOLD_COUNT}: "
            f"accuracy={fold_metrics[-1]['accuracy']:.4f}"
        )

    fold_scores = np.array([
        [
            fold["accuracy"],
            fold["classification_report"]["Phishing (0)"]["precision"],
            fold["classification_report"]["Phishing (0)"]["recall"],
            fold["classification_report"]["Phishing (0)"]["f1-score"],
        ]
        for fold in fold_metrics
    ])
    metric_names = [
        "accuracy", "phishing_precision", "phishing_recall", "phishing_f1"
    ]
    mean_scores = dict(zip(metric_names, fold_scores.mean(axis=0).tolist()))
    std_scores = dict(zip(metric_names, fold_scores.std(axis=0, ddof=1).tolist()))

    # Pooled out-of-fold scores evaluate the entire dataset without in-fold predictions.
    pooled_report = classification_report(
        y,
        out_of_fold_predictions,
        labels=[0, 1],
        target_names=["Phishing (0)", "Legitimate (1)"],
        zero_division=0,
        output_dict=True,
    )
    pooled_cm = confusion_matrix(y, out_of_fold_predictions, labels=[0, 1])
    metrics = {
        "evaluation": "5-fold StratifiedGroupKFold grouped by domain",
        "fold_count": FOLD_COUNT,
        "fold_metrics": fold_metrics,
        "mean_fold_metrics": mean_scores,
        "std_fold_metrics": std_scores,
        "accuracy": float(accuracy_score(y, out_of_fold_predictions)),
        "confusion_matrix_class_order": ["phishing (0)", "legitimate (1)"],
        "confusion_matrix": pooled_cm.tolist(),
        "classification_report": pooled_report,
        "training_rows_per_fold": [fold["training_rows"] for fold in fold_metrics],
        "test_rows_per_fold": [fold["test_rows"] for fold in fold_metrics],
        "all_rows": int(len(X)),
        "model": "RandomForestClassifier",
        "n_estimators": 300,
        "feature_source": "url_feature_extractor.extract_url_features with bundled PSL",
    }

    print("Mean 5-fold metrics:", json.dumps(mean_scores, indent=2))
    print("Sample standard deviation across folds:", json.dumps(std_scores, indent=2))
    print("Pooled out-of-fold confusion matrix (actual rows, predicted columns):")
    print(pooled_cm)
    print(classification_report(
        y,
        out_of_fold_predictions,
        labels=[0, 1],
        target_names=["Phishing (0)", "Legitimate (1)"],
        zero_division=0,
    ))

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (REPORTS_DIR / "raw_url_psl_evaluation_metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )
    importances = np.asarray(fold_importances)
    importance_table = pd.DataFrame({
        "importance": importances.mean(axis=0),
        "importance_std": importances.std(axis=0, ddof=1),
    }, index=FEATURES).sort_values("importance", ascending=False)
    importance_table.to_csv(REPORTS_DIR / "raw_url_psl_feature_importance.csv")

    # The deployment artifact is refit on all clean data after evaluation.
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
            "cross_validation_metrics": metrics,
        },
        RAW_MODEL_PATH,
    )
    print(f"Final all-data model saved: {RAW_MODEL_PATH}")


if __name__ == "__main__":
    main()
