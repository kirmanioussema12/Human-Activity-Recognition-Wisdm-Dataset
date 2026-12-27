"""Load and normalize WISDM CSV files, including literal quoted headers."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional, Union

import numpy as np
import pandas as pd

from .config import DEFAULT_DATA_PATH, FEATURE_COLUMNS


def normalize_column_names(frame: pd.DataFrame) -> pd.DataFrame:
    """Strip quote characters/spaces around headers from the published CSVs."""
    result = frame.copy()
    cleaned: list[str] = []
    for column in result.columns:
        name = str(column).strip()
        while len(name) >= 2 and name[0] == name[-1] and name[0] in {'"', "'"}:
            name = name[1:-1].strip()
        cleaned.append(name)
    result.columns = cleaned
    return result


def resolve_data_path(path: Optional[Union[str, Path]] = None) -> Path:
    resolved = Path(path) if path is not None else DEFAULT_DATA_PATH
    if not resolved.exists():
        raise FileNotFoundError(
            f"Could not find WISDM CSV {resolved}. Pass --data /path/to/WISDM_cleaned.csv "
            "or place the file under Data_WISDM/."
        )
    return resolved


def load_wisdm_data(
    path: Optional[Union[str, Path]] = None,
    *,
    validate: bool = True,
) -> pd.DataFrame:
    """Read a raw or cleaned WISDM CSV and return canonical 30 features + class.

    Both ``WISDM.csv`` (46 columns with metadata) and ``WISDM_cleaned.csv``
    (31 columns) are accepted.  Non-sequence metadata columns are ignored.
    """
    resolved = resolve_data_path(path)
    frame = normalize_column_names(pd.read_csv(resolved))
    if "class" not in frame.columns:
        raise ValueError(f"{resolved} is missing the 'class' activity column.")

    missing_features = [c for c in FEATURE_COLUMNS if c not in frame.columns]
    if missing_features:
        raise ValueError(
            f"{resolved} is missing expected sequence columns: {missing_features[:10]}..."
        )

    features = frame[FEATURE_COLUMNS].apply(pd.to_numeric, errors="coerce")
    if validate:
        nan_columns = [c for c in FEATURE_COLUMNS if features[c].isna().any()]
        if nan_columns:
            raise ValueError(
                f"{resolved} contains non-numeric/missing values in: {nan_columns[:10]}..."
            )
    clean = features.copy()
    clean["class"] = frame["class"].astype(str).str.strip()
    return clean


def load_wisdm_raw(path: Optional[Union[str, Path]] = None) -> pd.DataFrame:
    """Load the raw ``WISDM.csv`` table (metadata + 30 sequence features)."""
    resolved = Path(path) if path is not None else DEFAULT_DATA_PATH
    if not Path(resolved).exists():
        from .config import DEFAULT_RAW_DATA_PATH

        resolved = DEFAULT_RAW_DATA_PATH
    resolved = resolve_data_path(resolved)
    frame = normalize_column_names(pd.read_csv(resolved))
    if not {"user", "class"}.issubset(frame.columns):
        raise ValueError(f"{resolved} does not look like the raw WISDM table.")
    return frame


def inspect_dataset(path: Optional[Union[str, Path]] = None) -> dict[str, Any]:
    """Return shape, feature count, and class counts for reporting/inspection."""
    frame = load_wisdm_data(path)
    counts = frame["class"].value_counts()
    return {
        "path": str(resolve_data_path(path)),
        "shape": tuple(frame.shape),
        "num_samples": int(len(frame)),
        "num_features": len(FEATURE_COLUMNS),
        "classes": sorted(frame["class"].unique().tolist()),
        "class_counts": {str(k): int(v) for k, v in counts.items()},
    }


def class_counts_from_labels(labels: Any, label_encoder: Any = None) -> dict[str, int]:
    labels_array = np.asarray(labels)
    if label_encoder is not None:
        values = label_encoder.inverse_transform(labels_array.astype(int))
    else:
        values = labels_array
    unique, counts = np.unique(values, return_counts=True)
    return {str(k): int(v) for k, v in zip(unique, counts)}
