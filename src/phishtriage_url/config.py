"""Project paths."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DATA = PROJECT_ROOT / "data" / "raw" / "PhiUSIIL_Phishing_URL_Dataset.csv"
PROCESSED_DATA = PROJECT_ROOT / "data" / "processed" / "phiusiil_set1_clean.csv"
SPLIT_REPORT = PROJECT_ROOT / "data" / "splits" / "domain_holdout.csv"
MODEL_PATH = PROJECT_ROOT / "models" / "random_forest_url_set1_tuned.joblib"
REPORTS_DIR = PROJECT_ROOT / "reports"

RAW_URL_PROCESSED_DATA = PROJECT_ROOT / "data" / "processed" / "phiusiil_raw_url_set1_psl.csv"
