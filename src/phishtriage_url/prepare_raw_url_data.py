"""Build a consistent URL-only feature dataset from raw URL strings."""

import json

import pandas as pd

from .config import RAW_DATA, REPORTS_DIR, PROJECT_ROOT
from .feature_columns import DOMAIN, FEATURES, LABEL, URL
from .url_feature_extractor import extract_url_features

OUTPUT_PATH = PROJECT_ROOT / "data" / "processed" / "phiusiil_raw_url_set1_psl.csv"


def prepare_raw_url_dataset() -> pd.DataFrame:
    if not RAW_DATA.exists():
        raise FileNotFoundError(f"Raw dataset not found: {RAW_DATA}")

    source = pd.read_csv(RAW_DATA, usecols=[URL, DOMAIN, LABEL])
    data = source.dropna(subset=[URL, DOMAIN, LABEL]).copy()
    data[URL] = data[URL].astype("string").str.strip()
    data[DOMAIN] = data[DOMAIN].astype("string").str.strip()
    data[LABEL] = pd.to_numeric(data[LABEL], errors="coerce")
    data = data.dropna(subset=[URL, DOMAIN, LABEL]).copy()
    data = data[(data[URL] != "") & (data[DOMAIN] != "")].copy()

    unexpected = set(data[LABEL].unique()) - {0, 1}
    if unexpected:
        raise ValueError(f"Unexpected label values: {unexpected}")
    data[LABEL] = data[LABEL].astype("int8")

    label_counts = data.groupby(URL)[LABEL].nunique()
    conflicts = label_counts[label_counts > 1].index
    if len(conflicts):
        raise ValueError(
            f"Found {len(conflicts)} URLs with conflicting labels; inspect before training."
        )

    source_rows = len(data)
    data = data.drop_duplicates(subset=URL, keep="first").copy()
    duplicates_removed = source_rows - len(data)

    feature_records = []
    kept_rows = []
    extraction_errors = 0
    for index, row in data.iterrows():
        try:
            feature_records.append(extract_url_features(str(row[URL])))
            kept_rows.append(index)
        except (TypeError, ValueError):
            extraction_errors += 1

    kept = data.loc[kept_rows].reset_index(drop=True)
    features = pd.DataFrame(feature_records, columns=FEATURES)
    processed = pd.concat(
        [features, kept[[LABEL, URL, DOMAIN]].reset_index(drop=True)], axis=1
    )

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    processed.to_csv(OUTPUT_PATH, index=False)

    summary = {
        "input_rows_after_basic_validation": int(source_rows),
        "duplicate_urls_removed": int(duplicates_removed),
        "url_feature_extraction_failures": int(extraction_errors),
        "rows_written": int(len(processed)),
        "feature_count": len(FEATURES),
        "labels": {
            "0_phishing": int((processed[LABEL] == 0).sum()),
            "1_legitimate": int((processed[LABEL] == 1).sum()),
        },
        "feature_source": "url_feature_extractor.extract_url_features with bundled PSL",
    }
    (REPORTS_DIR / "raw_url_psl_dataset_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(f"Saved raw-URL feature dataset: {OUTPUT_PATH}")
    print(json.dumps(summary, indent=2))
    return processed


if __name__ == "__main__":
    prepare_raw_url_dataset()
