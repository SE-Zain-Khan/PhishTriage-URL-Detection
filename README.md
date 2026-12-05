# PhishTriage URL Random Forest

Set 1 URL-model workspace for the PhiUSIIL phishing URL dataset.

## What this project currently does

1. Reads the original CSV from `data/raw/` and leaves it unchanged.
2. Validates the target and 18 numeric URL-structure features, handles non-finite/missing values, checks conflicting labels, and removes exact duplicate URLs.
3. Tunes a Random Forest with domain-grouped cross-validation inside a development partition.
4. Evaluates the selected model on a held-out domain fold.
5. Refits the selected settings on all cleaned data and saves the final model and reports.
6. Predicts from a JSON object containing the 18 feature values.

**Important:** training uses PhiUSIIL's precomputed feature columns. `predict.py` accepts those feature values, not a raw URL. Before connecting this model to PhishTriage, implement and verify an extractor that computes the same 18 features from a new URL.

Labels: `0 = phishing`, `1 = legitimate`.

## Setup (Windows PowerShell)

```powershell
cd C:\Users\user\Desktop\model
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -e .
```

## Run the workflow

```powershell
python -m phishtriage_url.prepare_data
C
```

The training command performs 3-fold grouped tuning across a small randomized parameter search, evaluates on a held-out domain fold, then fits a final model using all cleaned rows. It can take time because each candidate trains multiple forests.

Generated files:

- `data/processed/phiusiil_set1_clean.csv`
- `data/splits/domain_holdout.csv`
- `reports/hyperparameter_search.csv`
- `reports/evaluation_metrics.json`
- `reports/feature_importance.csv`
- `models/random_forest_url_set1_tuned.joblib`

## Predict from precomputed features

Create a JSON file with all 18 feature keys from `src/phishtriage_url/feature_columns.py`, then run:

```powershell
python -m phishtriage_url.predict --features-json path\to\features.json
```

The training and prediction input columns must match exactly and be in the same order. The model score is one signal for the larger PhishTriage risk-scoring workflow.

## Dataset attribution

PhiUSIIL Phishing URL (Website), UCI Machine Learning Repository. Preserve the dataset attribution and CC BY 4.0 license when sharing derived work.


## Direct prediction from a raw URL

The direct-URL model uses `url_feature_extractor.py` both when rebuilding the training data and when predicting. The extractor does not visit the website. Its explicit feature definitions are documented in the module. This raw-URL model is a separate artifact from the earlier model trained on PhiUSIIL's precomputed columns.

Run these commands from the project root after setup:

```powershell
python -m phishtriage_url.prepare_raw_url_data
python -m phishtriage_url.train_raw_url
python -m phishtriage_url.predict_url --url "https://example.com/account"
```

The final command prints the class, class probabilities, and extracted feature values. The raw URL is parsed locally; the website is not opened.


### Public-suffix-aware model version

The direct-URL model now uses `tldextract` with its bundled Public Suffix List snapshot and disables network fetching. The extractor uses the PSL to count subdomains and measure suffix length, including private suffix boundaries. The corrected model is saved as `models/random_forest_url_set1_raw_psl.joblib`; the prior raw-URL model remains available for comparison.

`python -m phishtriage_url.train_raw_url` evaluates five domain-grouped folds and saves each fold's metrics, pooled out-of-fold metrics, and mean and standard deviation across folds to `reports/raw_url_psl_evaluation_metrics.json`. It also averages feature importance across folds. After evaluation, it fits the deployment model on all clean rows. Re-run the `prepare_raw_url_data`, `train_raw_url`, and `predict_url` commands above after setting up the added dependency.

Live domain reputation (for example, VirusTotal or DNS/WHOIS evidence) is a separate signal. This project does not fabricate reputation values or call an external reputation service; connect a configured provider in the PhishTriage risk-scoring layer.
