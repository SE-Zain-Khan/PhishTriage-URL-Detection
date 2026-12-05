"""Validate and prepare the PhiUSIIL Set 1 data."""

import json

import numpy as np
import pandas as pd

from .config import PROCESSED_DATA, RAW_DATA, REPORTS_DIR
from .feature_columns import DOMAIN, FEATURES, LABEL, URL


def prepare_dataset() -> pd.DataFrame:
    if not RAW_DATA.exists():
        raise FileNotFoundError(f"Raw dataset not found: {RAW_DATA}")

    source = pd.read_csv(RAW_DATA)
    required = FEATURES + [LABEL, URL, DOMAIN]
    missing = [column for column in required if column not in source.columns]
    if missing:
        raise ValueError(f"CSV is missing required columns: {missing}")

    data = source[required].copy()
    original_rows = len(data)

    # Convert only model features and the target; URL and Domain stay text.
    for column in FEATURES + [LABEL]:
        data[column] = pd.to_numeric(data[column], errors="coerce")

    # Treat positive/negative infinity as invalid numeric feature values.
    data[FEATURES] = data[FEATURES].replace([np.inf, -np.inf], np.nan)
    data[URL] = data[URL].astype("string").str.strip()
    data[DOMAIN] = data[DOMAIN].astype("string").str.strip()

    before_dropna = len(data)
    data = data.dropna(subset=FEATURES + [LABEL, URL, DOMAIN]).copy()
    data = data[(data[URL] != "") & (data[DOMAIN] != "")].copy()
    invalid_rows_removed = before_dropna - len(data)

    # Validate labels before integer casting so values such as 0.5 are rejected.
    unexpected = set(data[LABEL].unique()) - {0, 1}
    if unexpected:
        raise ValueError(f"Unexpected labels (expected 0/1): {unexpected}")
    data[LABEL] = data[LABEL].astype("int8")

    # Never choose arbitrarily if an exact URL has inconsistent labels.
    label_counts = data.groupby(URL)[LABEL].nunique()
    conflicts = label_counts[label_counts > 1].index
    if len(conflicts):
        examples = data[data[URL].isin(conflicts)][[URL, LABEL]].head(20)
        raise ValueError(
            "Found URLs with conflicting labels. Inspect these rows before "
            f"training:\n{examples.to_string(index=False)}"
        )

    before_dedup = len(data)
    data = data.drop_duplicates(subset=URL, keep="first").copy()
    duplicate_urls_removed = before_dedup - len(data)
    data = data.reset_index(drop=True)

    PROCESSED_DATA.parent.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    data.to_csv(PROCESSED_DATA, index=False)

    summary = {
        "source_rows": int(original_rows),
        "invalid_or_missing_rows_removed": int(invalid_rows_removed),
        "duplicate_url_rows_removed": int(duplicate_urls_removed),
        "clean_rows": int(len(data)),
        "feature_count": int(len(FEATURES)),
        "labels": {
            "0_phishing": int((data[LABEL] == 0).sum()),
            "1_legitimate": int((data[LABEL] == 1).sum()),
        },
        "unique_domains": int(data[DOMAIN].nunique()),
    }
    (REPORTS_DIR / "dataset_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    print(f"Prepared data: {PROCESSED_DATA}")
    print(json.dumps(summary, indent=2))
    return data


if __name__ == "__main__":
    prepare_dataset()
