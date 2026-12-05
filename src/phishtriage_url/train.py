"""Group-aware tuning, evaluation, and final Random Forest training."""

import json

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    make_scorer,
    precision_score,
    recall_score,
)
from sklearn.model_selection import RandomizedSearchCV, StratifiedGroupKFold

from .config import MODEL_PATH, REPORTS_DIR, SPLIT_REPORT
from .feature_columns import DOMAIN, FEATURES, LABEL, LABEL_MAPPING, URL
from .prepare_data import prepare_dataset


def main() -> None:
    data = prepare_dataset()
    X = data[FEATURES].copy()
    y = data[LABEL].copy()
    groups = data[DOMAIN].astype(str)

    # Outer split: reserve one domain fold for the final evaluation.
    outer_cv = StratifiedGroupKFold(
        n_splits=5, shuffle=True, random_state=42
    )
    development_idx, test_idx = next(outer_cv.split(X, y, groups=groups))

    X_dev, y_dev = X.iloc[development_idx], y.iloc[development_idx]
    dev_groups = groups.iloc[development_idx]
    X_test, y_test = X.iloc[test_idx], y.iloc[test_idx]
    test_groups = groups.iloc[test_idx]

    if not set(dev_groups).isdisjoint(set(test_groups)):
        raise AssertionError("Domain overlap found between development/test.")
    if set(y_dev.unique()) != {0, 1} or set(y_test.unique()) != {0, 1}:
        raise ValueError("A split is missing a label; adjust the split seed.")

    # Save the holdout assignment so this evaluation can be reproduced.
    split_audit = data[[URL, DOMAIN]].copy()
    split_audit["partition"] = "development"
    split_audit.loc[test_idx, "partition"] = "final_test"
    SPLIT_REPORT.parent.mkdir(parents=True, exist_ok=True)
    split_audit.to_csv(SPLIT_REPORT, index=False)

    # Inner group CV selects hyperparameters only within development data.
    inner_cv = StratifiedGroupKFold(
        n_splits=3, shuffle=True, random_state=43
    )
    phishing_f1 = make_scorer(f1_score, pos_label=0)
    phishing_recall = make_scorer(recall_score, pos_label=0)

    parameter_options = {
        "n_estimators": [100, 200, 300],
        "max_depth": [None, 15, 25, 40],
        "min_samples_split": [2, 5, 10],
        "min_samples_leaf": [1, 2, 4],
        "max_features": ["sqrt", 0.5],
        "class_weight": [None, "balanced_subsample"],
    }

    search = RandomizedSearchCV(
        estimator=RandomForestClassifier(random_state=42, n_jobs=-1),
        param_distributions=parameter_options,
        n_iter=6,
        scoring={"phishing_f1": phishing_f1,
                 "phishing_recall": phishing_recall},
        refit="phishing_f1",
        cv=inner_cv,
        random_state=42,
        n_jobs=1,
        verbose=2,
        return_train_score=True,
    )

    print("Starting grouped hyperparameter search (18 model fits).")
    search.fit(X_dev, y_dev, groups=dev_groups)
    print("Best parameters:", search.best_params_)
    print("Best inner-CV phishing F1:", round(search.best_score_, 4))

    # Evaluate the selected development model exactly once on the holdout.
    evaluation_model = search.best_estimator_
    predictions = evaluation_model.predict(X_test)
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
        "phishing_precision": float(
            precision_score(y_test, predictions, pos_label=0, zero_division=0)
        ),
        "phishing_recall": float(
            recall_score(y_test, predictions, pos_label=0, zero_division=0)
        ),
        "phishing_f1": float(
            f1_score(y_test, predictions, pos_label=0, zero_division=0)
        ),
        "confusion_matrix_class_order": ["phishing (0)", "legitimate (1)"],
        "confusion_matrix": cm.tolist(),
        "classification_report": report,
        "development_rows": int(len(X_dev)),
        "final_test_rows": int(len(X_test)),
        "clean_rows": int(len(X)),
        "best_parameters": search.best_params_,
        "inner_cv_best_phishing_f1": float(search.best_score_),
    }

    print("\nHeld-out domain-fold metrics:")
    print(json.dumps({k: v for k, v in metrics.items()
                      if k != "classification_report"}, indent=2))
    print("\nClassification report:")
    print(classification_report(
        y_test,
        predictions,
        labels=[0, 1],
        target_names=["Phishing (0)", "Legitimate (1)"],
        zero_division=0,
    ))

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (REPORTS_DIR / "evaluation_metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )
    pd.DataFrame(search.cv_results_).to_csv(
        REPORTS_DIR / "hyperparameter_search.csv", index=False
    )

    # Production artifact: refit chosen settings on all cleaned rows.
    final_model = RandomForestClassifier(
        **search.best_params_, random_state=42, n_jobs=-1
    )
    final_model.fit(X, y)

    importance = pd.Series(
        final_model.feature_importances_, index=FEATURES, name="importance"
    ).sort_values(ascending=False)
    importance.to_csv(REPORTS_DIR / "feature_importance.csv", header=True)

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "model": final_model,
            "features": FEATURES,
            "label_mapping": LABEL_MAPPING,
            "best_parameters": search.best_params_,
            "training_rows": int(len(X)),
            "feature_source": "PhiUSIIL precomputed feature columns",
            "holdout_metrics": metrics,
        },
        MODEL_PATH,
    )

    print(f"\nFinal model saved to: {MODEL_PATH}")
    print(f"Reports saved under: {REPORTS_DIR}")


if __name__ == "__main__":
    main()
