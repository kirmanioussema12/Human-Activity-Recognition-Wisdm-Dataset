"""Jitter, time-warp, class-specific augmentation, SMOTE, and class weights."""

from __future__ import annotations

from collections import Counter
from typing import Any, Callable, Iterable, Optional

import numpy as np
from sklearn.utils.class_weight import compute_class_weight

from .config import JITTER_SIGMA, RANDOM_STATE, TIME_WARP_SIGMA


def add_jitter(
    X: Any,
    sigma: float = JITTER_SIGMA,
    *,
    rng: Optional[Any] = None,
) -> np.ndarray:
    """Add i.i.d. Gaussian noise to every sequence value."""
    generator = rng if rng is not None else np.random.default_rng(RANDOM_STATE)
    array = np.asarray(X, dtype=float)
    noise = generator.normal(loc=0.0, scale=sigma, size=array.shape)
    return array + noise


def time_warp(
    X: Any,
    sigma: float = TIME_WARP_SIGMA,
    *,
    rng: Optional[Any] = None,
) -> np.ndarray:
    """Time-warp each sequence with cubic-spline resampling, as in exp. 4/5."""
    try:
        from scipy.interpolate import CubicSpline
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("scipy is required for time-warp augmentation.") from exc

    generator = rng if rng is not None else np.random.default_rng(RANDOM_STATE)
    array = np.asarray(X, dtype=float)
    if array.ndim != 3:
        raise ValueError("time_warp expects sequences with shape (n, timesteps, features).")
    n_samples, n_steps, _ = array.shape
    original_steps = np.arange(n_steps, dtype=float)
    warped_output = np.zeros_like(array)
    for index in range(n_samples):
        warp = generator.normal(loc=1.0, scale=sigma, size=(n_steps,))
        warped_steps = np.cumsum(warp)
        span = warped_steps.max() - warped_steps.min()
        if span <= 1e-12:
            warped_output[index] = array[index]
            continue
        warped_steps = (warped_steps - warped_steps.min()) / span * (n_steps - 1)
        spline = CubicSpline(original_steps, array[index], axis=0)
        warped_output[index] = spline(warped_steps)
    return warped_output


def augment_minority_classes(
    X: Any,
    y: Any,
    classes_to_augment: Iterable[int],
    augment_func: Callable[..., np.ndarray],
    *,
    augment_factor: int = 2,
    rng: Optional[Any] = None,
    **kwargs: Any,
) -> tuple[np.ndarray, np.ndarray]:
    """Append ``augment_factor`` synthetic copies for each selected class."""
    X_arr = np.asarray(X, dtype=float)
    y_arr = np.asarray(y).astype(int).ravel()
    class_ids = [int(cls) for cls in classes_to_augment]
    if not class_ids:
        return X_arr.copy(), y_arr.copy()
    augmented_X: list[np.ndarray] = []
    augmented_y: list[np.ndarray] = []
    for cls in class_ids:
        X_cls = X_arr[y_arr == cls]
        if len(X_cls) == 0:
            continue
        for _ in range(int(augment_factor)):
            augmented_X.append(augment_func(X_cls, rng=rng, **kwargs))
            augmented_y.append(np.full(len(X_cls), cls, dtype=int))
    if not augmented_X:
        return X_arr.copy(), y_arr.copy()
    return (
        np.concatenate([X_arr, *augmented_X], axis=0),
        np.concatenate([y_arr, *augmented_y], axis=0),
    )


def augment_specific_classes(
    X: Any,
    y: Any,
    class_sample_map: dict[int, int],
    augment_func: Callable[..., np.ndarray],
    *,
    rng: Optional[Any] = None,
    **kwargs: Any,
) -> tuple[np.ndarray, np.ndarray]:
    """Add an explicit number of resampled/augmented rows per class."""
    generator = rng if rng is not None else np.random.default_rng(RANDOM_STATE)
    X_arr = np.asarray(X, dtype=float)
    y_arr = np.asarray(y).astype(int).ravel()
    augmented_X: list[np.ndarray] = []
    augmented_y: list[np.ndarray] = []
    for cls, n_samples in class_sample_map.items():
        cls_id = int(cls)
        n_requested = int(n_samples)
        if n_requested <= 0:
            continue
        X_cls = X_arr[y_arr == cls_id]
        if len(X_cls) == 0:
            continue
        indices = generator.choice(len(X_cls), size=n_requested, replace=True)
        sampled = X_cls[indices]
        augmented_X.append(augment_func(sampled, rng=generator, **kwargs))
        augmented_y.append(np.full(n_requested, cls_id, dtype=int))
    if not augmented_X:
        return X_arr.copy(), y_arr.copy()
    return (
        np.concatenate([X_arr, *augmented_X], axis=0),
        np.concatenate([y_arr, *augmented_y], axis=0),
    )


def balance_training_fold(
    X_train: Any,
    y_train: Any,
    *,
    excluded_classes: Iterable[int] = (),
    use_time_warp: bool = True,
    jitter_sigma: float = JITTER_SIGMA,
    warp_sigma: float = TIME_WARP_SIGMA,
    rng: Optional[Any] = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Balance a training fold with jitter and time-warp (experiences 4/5).

    For each non-excluded class, ``n_to_add = max_count - class_count`` new
    rows of jittered and ``n_to_add`` time-warped rows are appended, matching
    the notebooks' two-augmentation strategy.  Excluded classes (experience 5)
    are kept unchanged.  The combined training set is shuffled.
    """
    generator = rng if rng is not None else np.random.default_rng(RANDOM_STATE)
    X_arr = np.asarray(X_train, dtype=float)
    y_arr = np.asarray(y_train).astype(int).ravel()
    excluded = {int(cls) for cls in excluded_classes}
    counts = Counter(y_arr.tolist())
    max_count = max(counts.values()) if counts else 0
    balanced_X: list[np.ndarray] = []
    balanced_y: list[np.ndarray] = []

    for cls in np.unique(y_arr):
        cls_id = int(cls)
        X_cls = X_arr[y_arr == cls_id]
        y_cls = y_arr[y_arr == cls_id]
        if cls_id in excluded:
            balanced_X.append(X_cls)
            balanced_y.append(y_cls)
            continue
        n_to_add = max_count - len(X_cls)
        if n_to_add <= 0:
            balanced_X.append(X_cls)
            balanced_y.append(y_cls)
            continue
        reps = n_to_add // len(X_cls) + 1
        jittered_chunks = [
            add_jitter(X_cls, sigma=jitter_sigma, rng=generator) for _ in range(reps)
        ]
        X_jittered = np.concatenate(jittered_chunks, axis=0)[:n_to_add]
        pieces = [X_jittered]
        if use_time_warp:
            warped_chunks = [
                time_warp(X_cls, sigma=warp_sigma, rng=generator) for _ in range(reps)
            ]
            X_warped = np.concatenate(warped_chunks, axis=0)[:n_to_add]
            pieces.append(X_warped)
        X_augmented = np.concatenate(pieces, axis=0)
        y_augmented = np.full(len(X_augmented), cls_id, dtype=int)
        balanced_X.append(np.concatenate([X_cls, X_augmented], axis=0))
        balanced_y.append(np.concatenate([y_cls, y_augmented], axis=0))

    X_balanced = np.concatenate(balanced_X, axis=0)
    y_balanced = np.concatenate(balanced_y, axis=0)
    permutation = generator.permutation(len(X_balanced))
    return X_balanced[permutation], y_balanced[permutation]


def compute_class_weights(y: Any) -> dict[int, float]:
    """Return balanced class weights as a Keras-compatible ``{class_id: weight}``."""
    y_arr = np.asarray(y).astype(int).ravel()
    classes = np.unique(y_arr)
    weights = compute_class_weight(class_weight="balanced", classes=classes, y=y_arr)
    return {int(cls): float(weight) for cls, weight in zip(classes, weights)}


def apply_smote(
    X_flat: Any,
    y: Any,
    *,
    random_state: int = RANDOM_STATE,
) -> tuple[np.ndarray, np.ndarray]:
    """Run SMOTE on flat features, requiring ``imbalanced-learn``."""
    try:
        from imblearn.over_sampling import SMOTE
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError(
            "imbalanced-learn is required for SMOTE: pip install imbalanced-learn"
        ) from exc
    sampler = SMOTE(random_state=random_state)
    X_resampled, y_resampled = sampler.fit_resample(
        np.asarray(X_flat, dtype=float), np.asarray(y).astype(int).ravel()
    )
    return np.asarray(X_resampled, dtype=float), np.asarray(y_resampled, dtype=int)
