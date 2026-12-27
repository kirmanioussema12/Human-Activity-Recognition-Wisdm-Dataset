"""Metrics, reports, plots, and optional SHAP explainability for WISDM."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Optional, Sequence, Union

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)

from .preprocessing import time_major_feature_names


def evaluate_predictions(
    y_true: Any,
    probabilities: Any,
    class_names: Sequence[str],
) -> dict[str, Any]:
    """Compute accuracy, macro F1, per-class metrics, report, and confusion matrix."""
    y_true_arr = np.asarray(y_true).astype(int).ravel()
    probs_arr = np.asarray(probabilities, dtype=float)
    if probs_arr.ndim != 2:
        raise ValueError("probabilities must have shape (n_samples, n_classes).")
    y_pred = np.argmax(probs_arr, axis=1)
    names = [str(name) for name in class_names]
    labels = list(range(len(names)))

    report_dict = classification_report(
        y_true_arr,
        y_pred,
        labels=labels,
        target_names=names,
        output_dict=True,
        zero_division=0,
    )
    report_text = classification_report(
        y_true_arr,
        y_pred,
        labels=labels,
        target_names=names,
        zero_division=0,
    )
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true_arr, y_pred, labels=labels, average=None, zero_division=0
    )
    per_class = {
        name: {
            "precision": float(precision[idx]),
            "recall": float(recall[idx]),
            "f1": float(f1[idx]),
            "support": int(support[idx]),
        }
        for idx, name in enumerate(names)
    }
    matrix = confusion_matrix(y_true_arr, y_pred, labels=labels)
    return {
        "accuracy": float(accuracy_score(y_true_arr, y_pred)),
        "f1_macro": float(f1_score(y_true_arr, y_pred, average="macro", zero_division=0)),
        "precision_macro": float(precision_recall_fscore_support(
            y_true_arr, y_pred, labels=labels, average="macro", zero_division=0
        )[0]),
        "recall_macro": float(precision_recall_fscore_support(
            y_true_arr, y_pred, labels=labels, average="macro", zero_division=0
        )[1]),
        "classification_report": report_dict,
        "classification_report_text": report_text,
        "confusion_matrix": matrix,
        "per_class": per_class,
        "y_pred": y_pred,
    }


def _pyplot():
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("matplotlib is required for plotting.") from exc
    return plt


def _finish(fig, *, show: bool, save_path: Optional[Union[str, Path]]) -> Any:
    plt = _pyplot()
    if save_path is not None:
        path = Path(save_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)
    return fig


def plot_class_distribution(
    counts: Mapping[str, int],
    *,
    title: str = "Class distribution",
    show: bool = False,
    save_path: Optional[Union[str, Path]] = None,
):
    """Bar chart for activity counts."""
    plt = _pyplot()
    names = list(counts.keys())
    values = [int(counts[name]) for name in names]
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.bar(names, values)
    ax.set_xlabel("Activity")
    ax.set_ylabel("Samples")
    ax.set_title(title)
    ax.tick_params(axis="x", rotation=35)
    for idx, value in enumerate(values):
        ax.text(idx, value, str(value), ha="center", va="bottom", fontsize=8)
    fig.tight_layout()
    return _finish(fig, show=show, save_path=save_path)


def plot_confusion_matrix(
    matrix: Any,
    class_names: Sequence[str],
    *,
    title: str = "Confusion matrix",
    show: bool = False,
    save_path: Optional[Union[str, Path]] = None,
):
    """Annotated heatmap for a confusion matrix."""
    plt = _pyplot()
    array = np.asarray(matrix)
    names = [str(name) for name in class_names]
    fig, ax = plt.subplots(figsize=(8, 6.5))
    image = ax.imshow(array, cmap="Blues")
    fig.colorbar(image, ax=ax)
    ax.set_xticks(range(len(names)), names, rotation=35, ha="right")
    ax.set_yticks(range(len(names)), names)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    for row in range(array.shape[0]):
        for col in range(array.shape[1]):
            value = int(array[row, col])
            ax.text(col, row, str(value), ha="center", va="center", fontsize=8)
    fig.tight_layout()
    return _finish(fig, show=show, save_path=save_path)


def plot_training_curves(
    history: Any,
    *,
    title: str = "Training history",
    show: bool = False,
    save_path: Optional[Union[str, Path]] = None,
):
    """Plot loss and accuracy curves from a Keras History object or dict."""
    plt = _pyplot()
    values = history.history if hasattr(history, "history") else dict(history)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    if "loss" in values:
        axes[0].plot(values["loss"], label="train loss")
        if "val_loss" in values:
            axes[0].plot(values["val_loss"], label="val loss")
        axes[0].set_title("Loss")
        axes[0].set_xlabel("Epoch")
        axes[0].legend()
    metric_key = "accuracy" if "accuracy" in values else ("acc" if "acc" in values else None)
    if metric_key is not None:
        axes[1].plot(values[metric_key], label="train accuracy")
        val_key = f"val_{metric_key}"
        if val_key in values:
            axes[1].plot(values[val_key], label="val accuracy")
        axes[1].set_title("Accuracy")
        axes[1].set_xlabel("Epoch")
        axes[1].legend()
    fig.suptitle(title)
    fig.tight_layout()
    return _finish(fig, show=show, save_path=save_path)


def run_shap_analysis(
    model: Any,
    X_train_augmented: Any,
    X_val: Any,
    class_names: Sequence[str],
    *,
    background_size: int = 100,
    n_samples: int = 100,
    random_state: int = 42,
    show: bool = False,
    output_dir: Optional[Union[str, Path]] = None,
    prefix: str = "shap",
) -> dict[str, Any]:
    """Optional SHAP DeepExplainer analysis for the experience-5 attention model."""
    try:
        import shap
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("shap is required for SHAP explainability: pip install shap") from exc

    rng = np.random.default_rng(random_state)
    train_arr = np.asarray(X_train_augmented, dtype=float)
    val_arr = np.asarray(X_val, dtype=float)
    background_count = min(background_size, len(train_arr))
    sample_count = min(n_samples, len(val_arr))
    background_idx = rng.choice(len(train_arr), size=background_count, replace=False)
    sample_idx = rng.choice(len(val_arr), size=sample_count, replace=False)
    background = train_arr[background_idx]
    samples = val_arr[sample_idx]

    explainer = shap.DeepExplainer(model, background)
    raw_values = explainer.shap_values(samples)
    names = time_major_feature_names()
    out = Path(output_dir) if output_dir is not None else None
    samples_flat = samples.reshape(len(samples), -1)
    saved_plots: list[str] = []

    for class_index, class_name in enumerate(class_names):
        if isinstance(raw_values, list):
            class_values = np.asarray(raw_values[class_index])
        else:
            array = np.asarray(raw_values)
            if array.ndim == 4:
                class_values = array[..., class_index]
            else:
                class_values = array
        class_values = class_values.reshape(len(samples), -1)
        if show or out is not None:
            shap.summary_plot(
                class_values,
                samples_flat,
                feature_names=names,
                show=False,
            )
            plt = _pyplot()
            fig = plt.gcf()
            if out is not None:
                path = out / f"{prefix}_{class_name.lower()}.png"
                path.parent.mkdir(parents=True, exist_ok=True)
                fig.savefig(path, bbox_inches="tight")
                saved_plots.append(str(path))
            if show:
                plt.show()
            else:
                plt.close(fig)
    return {
        "available": True,
        "shap_values": raw_values,
        "sample_indices": sample_idx.tolist(),
        "saved_plots": saved_plots,
    }
