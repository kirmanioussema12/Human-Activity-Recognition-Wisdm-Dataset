"""Encoding, scaling, and sequence reshaping helpers for WISDM."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Union

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler

from .config import FEATURE_COLUMNS, NUM_AXES, TIMESTEPS, TIME_MAJOR_INDICES
from .data_loading import load_wisdm_data


@dataclass
class PreparedDataset:
    """Scaled time-major sequences and metadata for a full WISDM table."""

    X_sequences: np.ndarray
    X_flat: np.ndarray
    y: np.ndarray
    y_labels: np.ndarray
    label_encoder: LabelEncoder
    scaler: StandardScaler
    feature_names: list[str]
    class_names: list[str]


def extract_unscaled_arrays(
    frame: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray]:
    """Return canonical 30-column flat features and raw string labels."""
    missing = [c for c in FEATURE_COLUMNS if c not in frame.columns]
    if missing or "class" not in frame.columns:
        raise ValueError("Frame must contain the 30 X/Y/Z sequence columns and 'class'.")
    X = frame[FEATURE_COLUMNS].astype(float).to_numpy()
    y = frame["class"].astype(str).to_numpy()
    return X, y


def encode_labels(y_labels: Any) -> tuple[np.ndarray, LabelEncoder, list[str]]:
    """Fit a LabelEncoder and return integer labels, encoder, class names."""
    encoder = LabelEncoder()
    y_encoded = encoder.fit_transform(np.asarray(y_labels).ravel())
    return y_encoded.astype(int), encoder, [str(c) for c in encoder.classes_]


def reorder_flat_time_major(X_flat: Any) -> np.ndarray:
    """Reorder axis-major ``[X0..X9,Y0..Y9,Z0..Z9]`` to time-major ``X0,Y0,Z0,...``."""
    array = np.asarray(X_flat, dtype=float)
    if array.ndim != 2 or array.shape[1] != len(FEATURE_COLUMNS):
        raise ValueError(f"Expected flat array with shape (n, 30), got {array.shape}.")
    return array[:, TIME_MAJOR_INDICES]


def flatten_time_major(time_major: Any) -> np.ndarray:
    """Inverse of :func:`reorder_flat_time_major` for time-major flat arrays."""
    array = np.asarray(time_major, dtype=float)
    inverse = np.argsort(np.asarray(TIME_MAJOR_INDICES))
    return array[:, inverse]


def to_sequences(X_flat: Any) -> np.ndarray:
    """Convert canonical flat ``(n, 30)`` features into ``(n, 10, 3)`` sequences.

    The original notebooks called ``reshape(-1, 10, 3)`` directly on the
    axis-major column order, which mixes different time steps into each
    "feature".  Here columns are first reordered to ``[X_t, Y_t, Z_t]`` per
    timestep, preserving the intended 10-step tri-axial sequence.
    """
    array = np.asarray(X_flat, dtype=float)
    if array.ndim == 3:
        if array.shape[1:] != (TIMESTEPS, NUM_AXES):
            raise ValueError(f"Expected shape (n, {TIMESTEPS}, {NUM_AXES}), got {array.shape}.")
        return array.copy()
    time_major = reorder_flat_time_major(array)
    return time_major.reshape(-1, TIMESTEPS, NUM_AXES)


def sequences_to_canonical_flat(X_sequences: Any) -> np.ndarray:
    """Flatten ``(n, 10, 3)`` sequences back to axis-major 30-column order."""
    array = np.asarray(X_sequences, dtype=float)
    if array.ndim != 3:
        raise ValueError("X_sequences must have shape (n, 10, 3).")
    return flatten_time_major(array.reshape(len(array), -1))


def fit_scaler_and_sequences(
    X_train_flat: Any,
    *other_flat: Any,
) -> tuple[StandardScaler, np.ndarray, list[np.ndarray]]:
    """Fit StandardScaler on training flat features and build 3-D sequences."""
    scaler = StandardScaler()
    train_scaled = scaler.fit_transform(np.asarray(X_train_flat, dtype=float))
    sequences = [to_sequences(train_scaled)]
    for flat in other_flat:
        transformed = scaler.transform(np.asarray(flat, dtype=float))
        sequences.append(to_sequences(transformed))
    return scaler, sequences[0], sequences[1:]


def prepare_full_dataset(
    path: Optional[Union[str, Path]] = None,
    *,
    frame: Optional[pd.DataFrame] = None,
) -> PreparedDataset:
    """Load, encode, scale on the full table, and reshape to sequences.

    This mirrors the notebooks' full-data scaling for their SMOTE/augmented
    cross-validation experiments.  Fold-level holdout workflows in
    :mod:`training` fit the scaler only on the training split/fold.
    """
    data = load_wisdm_data(path) if frame is None else frame
    X_flat_raw, y_labels = extract_unscaled_arrays(data)
    y_encoded, encoder, class_names = encode_labels(y_labels)
    scaler = StandardScaler()
    X_flat_scaled = scaler.fit_transform(X_flat_raw)
    X_sequences = to_sequences(X_flat_scaled)
    return PreparedDataset(
        X_sequences=X_sequences,
        X_flat=X_flat_scaled,
        y=y_encoded,
        y_labels=y_labels,
        label_encoder=encoder,
        scaler=scaler,
        feature_names=list(FEATURE_COLUMNS),
        class_names=class_names,
    )


def prepare_unscaled_arrays(
    path: Optional[Union[str, Path]] = None,
    *,
    frame: Optional[pd.DataFrame] = None,
) -> tuple[np.ndarray, np.ndarray, LabelEncoder, list[str]]:
    """Return unscaled flat features, encoded labels, encoder, and class names."""
    data = load_wisdm_data(path) if frame is None else frame
    X_flat_raw, y_labels = extract_unscaled_arrays(data)
    y_encoded, encoder, class_names = encode_labels(y_labels)
    return X_flat_raw, y_encoded, encoder, class_names


def transform_sequences(scaler: StandardScaler, X_flat: Any) -> np.ndarray:
    """Scale pre-split flat features with a fitted scaler and reshape."""
    scaled = scaler.transform(np.asarray(X_flat, dtype=float))
    return to_sequences(scaled)


def time_major_feature_names(prefix: str = "t") -> list[str]:
    """Names matching ``(timestep, axis)`` flattened order for SHAP plots."""
    return [f"{prefix}{t}_axis{axis}" for t in range(TIMESTEPS) for axis in ("X", "Y", "Z")]
