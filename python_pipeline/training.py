"""Training workflows for WISDM experiences 1-5 and saved-model evaluation."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Optional, Sequence, Union

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split

from .augmentation import (
    add_jitter,
    apply_smote,
    augment_minority_classes,
    augment_specific_classes,
    balance_training_fold,
    compute_class_weights,
)
from .config import (
    EXP1_BILSTM_BATCH_SIZE,
    EXP1_BILSTM_EPOCHS,
    EXP1_BILSTM_TEST_SIZE,
    EXP1_SIMPLE_BATCH_SIZE,
    EXP1_SIMPLE_EPOCHS,
    EXP1_SIMPLE_TEST_SIZE,
    EXP1_SMOTE_BATCH_SIZE,
    EXP1_SMOTE_EPOCHS,
    EXP1_SMOTE_PATIENCE,
    EXP2_AUGMENT_CLASSES,
    EXP2_AUGMENT_FACTOR,
    EXP2_BATCH_SIZE,
    EXP2_EPOCHS,
    EXP2_PATIENCE,
    EXP3_BATCH_SIZE,
    EXP3_EPOCHS,
    EXP3_EXTRA_SAMPLES,
    EXP3_FIRST_AUGMENT_CLASSES,
    EXP3_FIRST_AUGMENT_FACTOR,
    EXP3_PATIENCE,
    EXP4_BATCH_SIZE,
    EXP4_EPOCHS,
    EXP4_PATIENCE,
    EXP5_BATCH_SIZE,
    EXP5_EPOCHS,
    EXP5_EXCLUDED_CLASSES,
    EXP5_PATIENCE,
    EXP5_SHAP_BACKGROUND,
    EXP5_SHAP_SAMPLES,
    FEATURE_COLUMNS,
    JITTER_SIGMA,
    JITTER_SIGMA_SMALL,
    N_SPLITS,
    RANDOM_STATE,
    TIME_WARP_SIGMA,
)
from .data_loading import class_counts_from_labels, inspect_dataset
from .evaluation import evaluate_predictions, run_shap_analysis
from .models import (
    _keras,
    build_exp1_cnn_bilstm_model,
    build_exp1_simple_cnn_lstm_model,
    build_exp1_smote_model,
    build_exp2_model,
    build_exp3_model,
    build_exp4_model,
    build_exp5_attention_model,
    load_model,
    save_model,
)
from .preprocessing import (
    PreparedDataset,
    fit_scaler_and_sequences,
    prepare_full_dataset,
    prepare_unscaled_arrays,
    sequences_to_canonical_flat,
    to_sequences,
)


def _build_callbacks(
    keras: Any,
    *,
    early_stopping_patience: Optional[int] = 10,
    reduce_lr_patience: Optional[int] = 3,
) -> list[Any]:
    callbacks: list[Any] = []
    if early_stopping_patience is not None and early_stopping_patience >= 0:
        callbacks.append(
            keras.callbacks.EarlyStopping(
                monitor="val_loss",
                patience=int(early_stopping_patience),
                restore_best_weights=True,
            )
        )
    if reduce_lr_patience is not None and reduce_lr_patience >= 0:
        callbacks.append(
            keras.callbacks.ReduceLROnPlateau(
                monitor="val_loss",
                factor=0.5,
                patience=int(reduce_lr_patience),
                min_lr=1e-6,
                verbose=0,
            )
        )
    return callbacks


def _prepare_fit_labels(
    keras: Any,
    y_train: np.ndarray,
    y_val: np.ndarray,
    num_classes: int,
    one_hot: bool,
) -> tuple[np.ndarray, np.ndarray]:
    if one_hot:
        return (
            keras.utils.to_categorical(y_train, num_classes=num_classes),
            keras.utils.to_categorical(y_val, num_classes=num_classes),
        )
    return y_train.copy(), y_val.copy()


def _fit_single_model(
    model: Any,
    X_train: Any,
    y_train_original: np.ndarray,
    y_train_fit: np.ndarray,
    X_val: Any,
    y_val_fit: np.ndarray,
    *,
    one_hot: bool,
    class_weight: Optional[dict[int, float]],
    epochs: int,
    batch_size: int,
    early_stopping_patience: Optional[int],
    reduce_lr_patience: Optional[int],
    verbose: int,
) -> Any:
    keras = _keras()
    fit_kwargs: dict[str, Any] = {
        "epochs": int(epochs),
        "batch_size": int(batch_size),
        "validation_data": (X_val, y_val_fit),
        "callbacks": _build_callbacks(
            keras,
            early_stopping_patience=early_stopping_patience,
            reduce_lr_patience=reduce_lr_patience,
        ),
        "verbose": int(verbose),
    }
    if class_weight:
        if one_hot:
            # class_weight with one-hot labels is applied as per-sample weights,
            # avoiding Keras backend inconsistencies for categorical losses.
            labels_for_weight = np.argmax(y_train_fit, axis=1)
            fit_kwargs["sample_weight"] = np.asarray(
                [float(class_weight.get(int(cls), 1.0)) for cls in labels_for_weight],
                dtype=float,
            )
        else:
            fit_kwargs["class_weight"] = {
                int(k): float(v) for k, v in class_weight.items()
            }
    return model.fit(X_train, y_train_fit, **fit_kwargs)


def cross_validate_sequences(
    X_sequences: np.ndarray,
    y: np.ndarray,
    model_builder: Callable[[], Any],
    *,
    class_names: Sequence[str],
    epochs: int = 50,
    batch_size: int = 32,
    patience: int = 10,
    reduce_lr_patience: Optional[int] = 3,
    n_splits: int = N_SPLITS,
    random_state: int = RANDOM_STATE,
    augment_fn: Optional[Callable[[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]] = None,
    class_weight_mode: str = "auto",
    fixed_class_weight: Optional[dict[int, float]] = None,
    one_hot: bool = False,
    verbose: int = 1,
    save_last_model_path: Optional[Union[str, Path]] = None,
) -> dict[str, Any]:
    """Run stratified k-fold CV for a compiled-model builder.

    ``augment_fn`` (if provided) is called inside each training fold only.
    Class weights default to balanced weights computed on that fold's
    (possibly augmented) training labels.
    """
    X_arr = np.asarray(X_sequences, dtype=float)
    y_arr = np.asarray(y).astype(int).ravel()
    names = [str(name) for name in class_names]
    skf = StratifiedKFold(
        n_splits=int(n_splits), shuffle=True, random_state=int(random_state)
    )
    folds: list[dict[str, Any]] = []
    f1_scores: list[float] = []
    last_model = None
    last_X_train_aug: Optional[np.ndarray] = None
    last_y_train_aug: Optional[np.ndarray] = None
    last_X_val: Optional[np.ndarray] = None
    last_y_val: Optional[np.ndarray] = None

    for fold_index, (train_idx, val_idx) in enumerate(
        skf.split(X_arr, y_arr), start=1
    ):
        X_train, y_train = X_arr[train_idx], y_arr[train_idx]
        X_val, y_val = X_arr[val_idx], y_arr[val_idx]

        if augment_fn is not None:
            X_train_fit, y_train_fit = augment_fn(X_train.copy(), y_train.copy())
        else:
            X_train_fit, y_train_fit = X_train.copy(), y_train.copy()

        if fixed_class_weight is not None:
            class_weight = {int(k): float(v) for k, v in fixed_class_weight.items()}
        elif class_weight_mode == "auto":
            class_weight = compute_class_weights(y_train_fit)
        elif class_weight_mode == "original":
            class_weight = compute_class_weights(y_train)
        else:
            class_weight = None

        keras = _keras()
        model = model_builder()
        y_train_labels, y_val_labels = _prepare_fit_labels(
            keras, y_train_fit, y_val, len(names), one_hot
        )
        history = _fit_single_model(
            model,
            X_train_fit,
            y_train_fit,
            y_train_labels,
            X_val,
            y_val_labels,
            one_hot=one_hot,
            class_weight=class_weight,
            epochs=epochs,
            batch_size=batch_size,
            early_stopping_patience=patience,
            reduce_lr_patience=reduce_lr_patience,
            verbose=verbose,
        )
        probabilities = model.predict(X_val, verbose=0)
        evaluation = evaluate_predictions(y_val, probabilities, names)
        f1_scores.append(evaluation["f1_macro"])
        fold_result = {
            "fold": fold_index,
            "accuracy": evaluation["accuracy"],
            "f1_macro": evaluation["f1_macro"],
            "precision_macro": evaluation["precision_macro"],
            "recall_macro": evaluation["recall_macro"],
            "classification_report": evaluation["classification_report"],
            "classification_report_text": evaluation["classification_report_text"],
            "confusion_matrix": evaluation["confusion_matrix"],
            "per_class": evaluation["per_class"],
            "history": history,
            "probabilities": probabilities,
            "predictions": evaluation["y_pred"],
            "y_val": y_val,
            "val_indices": val_idx,
            "original_train_size": int(len(X_train)),
            "augmented_train_size": int(len(X_train_fit)),
            "class_weights": class_weight,
        }
        folds.append(fold_result)
        last_model = model
        last_X_train_aug = X_train_fit
        last_y_train_aug = y_train_fit
        last_X_val = X_val
        last_y_val = y_val
        if verbose >= 1:
            print(
                f"Fold {fold_index}/{n_splits}: accuracy={evaluation['accuracy']:.4f}, "
                f"macro_f1={evaluation['f1_macro']:.4f}"
            )
        if verbose >= 2:
            print(evaluation["classification_report_text"])

    model_path: Optional[str] = None
    if save_last_model_path is not None and last_model is not None:
        model_path = str(save_model(last_model, save_last_model_path))

    mean_f1 = float(np.mean(f1_scores)) if f1_scores else float("nan")
    std_f1 = float(np.std(f1_scores)) if f1_scores else float("nan")
    if verbose >= 1:
        print(
            f"Average macro F1 across {len(f1_scores)} folds: "
            f"{mean_f1:.4f} +/- {std_f1:.4f}"
        )
    return {
        "folds": folds,
        "f1_scores": f1_scores,
        "f1_mean": mean_f1,
        "f1_std": std_f1,
        "accuracy_mean": float(np.mean([f["accuracy"] for f in folds])) if folds else float("nan"),
        "accuracy_std": float(np.std([f["accuracy"] for f in folds])) if folds else float("nan"),
        "last_model": last_model,
        "last_fold_X_train_augmented": last_X_train_aug,
        "last_fold_y_train_augmented": last_y_train_aug,
        "last_fold_X_val": last_X_val,
        "last_fold_y_val": last_y_val,
        "saved_model_path": model_path,
        "class_names": names,
    }


def run_holdout_experiment(
    X_flat_raw: np.ndarray,
    y: np.ndarray,
    *,
    class_names: Sequence[str],
    model_builder: Callable[[], Any],
    test_size: float = 0.2,
    epochs: int = 30,
    batch_size: int = 64,
    random_state: int = RANDOM_STATE,
    augment_training: bool = False,
    jitter_sigma: float = JITTER_SIGMA,
    one_hot: bool = False,
    use_class_weights: bool = False,
    early_stopping_patience: Optional[int] = None,
    reduce_lr_patience: Optional[int] = None,
    verbose: int = 1,
    save_model_path: Optional[Union[str, Path]] = None,
) -> dict[str, Any]:
    """Leakage-safe holdout workflow used by experience 1 cells 13 and 15."""
    X_train_flat, X_test_flat, y_train, y_test = train_test_split(
        np.asarray(X_flat_raw, dtype=float),
        np.asarray(y).astype(int).ravel(),
        test_size=float(test_size),
        random_state=int(random_state),
        stratify=np.asarray(y).astype(int).ravel(),
    )
    scaler, X_train_seq, others = fit_scaler_and_sequences(X_train_flat, X_test_flat)
    X_test_seq = others[0]

    X_train_fit = X_train_seq
    y_train_fit = y_train
    if augment_training:
        rng = np.random.default_rng(random_state)
        X_jittered = add_jitter(X_train_seq, sigma=jitter_sigma, rng=rng)
        X_train_fit = np.concatenate([X_train_seq, X_jittered], axis=0)
        y_train_fit = np.concatenate([y_train, y_train], axis=0)

    class_weight = compute_class_weights(y_train_fit) if use_class_weights else None
    names = [str(name) for name in class_names]
    keras = _keras()
    model = model_builder()
    y_train_labels, y_test_labels = _prepare_fit_labels(
        keras, y_train_fit, y_test, len(names), one_hot
    )
    history = _fit_single_model(
        model,
        X_train_fit,
        y_train_fit,
        y_train_labels,
        X_test_seq,
        y_test_labels,
        one_hot=one_hot,
        class_weight=class_weight,
        epochs=epochs,
        batch_size=batch_size,
        early_stopping_patience=early_stopping_patience,
        reduce_lr_patience=reduce_lr_patience,
        verbose=verbose,
    )
    probabilities = model.predict(X_test_seq, verbose=0)
    evaluation = evaluate_predictions(y_test, probabilities, names)
    model_path = str(save_model(model, save_model_path)) if save_model_path is not None else None
    if verbose >= 1:
        print(
            f"Holdout test accuracy={evaluation['accuracy']:.4f}, "
            f"macro_f1={evaluation['f1_macro']:.4f}"
        )
    return {
        "model": model,
        "history": history,
        "evaluation": evaluation,
        "scaler": scaler,
        "y_test": y_test,
        "probabilities": probabilities,
        "predictions": evaluation["y_pred"],
        "saved_model_path": model_path,
        "class_names": names,
        "train_size": int(len(X_train_fit)),
        "test_size": int(len(X_test_seq)),
    }


def _class_ids(label_encoder: Any, class_names: Sequence[str]) -> list[int]:
    available = set(str(name) for name in label_encoder.classes_)
    missing = [name for name in class_names if name not in available]
    if missing:
        raise ValueError(
            f"Dataset is missing expected activity class(es): {missing}. "
            f"Available classes: {sorted(available)}"
        )
    return [int(label_encoder.transform([name])[0]) for name in class_names]


def run_exp1_smote(
    path: Optional[Union[str, Path]] = None,
    *,
    output_dir: Optional[Union[str, Path]] = None,
    epochs: int = EXP1_SMOTE_EPOCHS,
    batch_size: int = EXP1_SMOTE_BATCH_SIZE,
    n_splits: int = N_SPLITS,
    random_state: int = RANDOM_STATE,
    verbose: int = 1,
) -> dict[str, Any]:
    """Experience 1: SMOTE on scaled flat data + residual CNN-LSTM CV."""
    out = Path(output_dir) if output_dir is not None else None
    dataset = prepare_full_dataset(path)
    X_resampled_flat, y_resampled = apply_smote(
        dataset.X_flat, dataset.y, random_state=random_state
    )
    X_resampled_sequences = to_sequences(X_resampled_flat)
    original_class_weight = compute_class_weights(dataset.y)
    result = cross_validate_sequences(
        X_resampled_sequences,
        y_resampled,
        lambda: build_exp1_smote_model(num_classes=len(dataset.class_names)),
        class_names=dataset.class_names,
        epochs=epochs,
        batch_size=batch_size,
        patience=EXP1_SMOTE_PATIENCE,
        reduce_lr_patience=3,
        n_splits=n_splits,
        random_state=random_state,
        fixed_class_weight=original_class_weight,
        one_hot=False,
        verbose=verbose,
        save_last_model_path=(out / "exp1_smote_last_fold.keras") if out else None,
    )
    result["original_counts"] = class_counts_from_labels(dataset.y, dataset.label_encoder)
    result["augmented_counts"] = class_counts_from_labels(y_resampled, dataset.label_encoder)
    result["augmented_size"] = int(len(y_resampled))
    result["dataset"] = dataset
    if out is not None:
        out.mkdir(parents=True, exist_ok=True)
        resampled_frame = pd.DataFrame(
            sequences_to_canonical_flat(X_resampled_sequences), columns=FEATURE_COLUMNS
        )
        resampled_frame["class"] = dataset.label_encoder.inverse_transform(y_resampled)
        csv_path = out / "WISDM_resampled_smote_pipeline.csv"
        resampled_frame.to_csv(csv_path, index=False)
        result["saved_resampled_csv"] = str(csv_path)
    return result


def run_exp1_holdout(
    path: Optional[Union[str, Path]] = None,
    *,
    output_dir: Optional[Union[str, Path]] = None,
    simple_epochs: int = EXP1_SIMPLE_EPOCHS,
    bilstm_epochs: int = EXP1_BILSTM_EPOCHS,
    batch_size: Optional[int] = None,
    random_state: int = RANDOM_STATE,
    verbose: int = 1,
) -> dict[str, Any]:
    """Experience 1 cells 13-15: simple CNN-LSTM and CNN-BiLSTM holdouts."""
    out = Path(output_dir) if output_dir is not None else None
    X_flat_raw, y_encoded, label_encoder, class_names = prepare_unscaled_arrays(path)
    num_classes = len(class_names)

    simple_batch = batch_size if batch_size is not None else EXP1_SIMPLE_BATCH_SIZE
    bilstm_batch = batch_size if batch_size is not None else EXP1_BILSTM_BATCH_SIZE

    if verbose >= 1:
        print("Experience 1 simple CNN-LSTM holdout")
    simple_result = run_holdout_experiment(
        X_flat_raw,
        y_encoded,
        class_names=class_names,
        model_builder=lambda: build_exp1_simple_cnn_lstm_model(num_classes=num_classes),
        test_size=EXP1_SIMPLE_TEST_SIZE,
        epochs=simple_epochs,
        batch_size=simple_batch,
        random_state=random_state,
        augment_training=False,
        one_hot=True,
        use_class_weights=False,
        early_stopping_patience=None,
        reduce_lr_patience=None,
        verbose=verbose,
        save_model_path=(out / "exp1_simple_cnn_lstm.keras") if out else None,
    )

    if verbose >= 1:
        print("\nExperience 1 CNN-BiLSTM holdout (jitter + class weights)")
    bilstm_result = run_holdout_experiment(
        X_flat_raw,
        y_encoded,
        class_names=class_names,
        model_builder=lambda: build_exp1_cnn_bilstm_model(num_classes=num_classes),
        test_size=EXP1_BILSTM_TEST_SIZE,
        epochs=bilstm_epochs,
        batch_size=bilstm_batch,
        random_state=random_state,
        augment_training=True,
        jitter_sigma=JITTER_SIGMA,
        one_hot=True,
        use_class_weights=True,
        early_stopping_patience=None,
        reduce_lr_patience=5,
        verbose=verbose,
        save_model_path=(out / "exp1_cnn_bilstm.keras") if out else None,
    )
    return {
        "simple": simple_result,
        "bilstm": bilstm_result,
        "class_names": class_names,
        "label_encoder": label_encoder,
        "original_counts": class_counts_from_labels(y_encoded, label_encoder),
    }


def run_exp2(
    path: Optional[Union[str, Path]] = None,
    *,
    output_dir: Optional[Union[str, Path]] = None,
    epochs: int = EXP2_EPOCHS,
    batch_size: int = EXP2_BATCH_SIZE,
    n_splits: int = N_SPLITS,
    random_state: int = RANDOM_STATE,
    verbose: int = 1,
) -> dict[str, Any]:
    """Experience 2: jitter Downstairs/Upstairs before stratified CV."""
    out = Path(output_dir) if output_dir is not None else None
    dataset = prepare_full_dataset(path)
    class_ids = _class_ids(dataset.label_encoder, EXP2_AUGMENT_CLASSES)
    rng = np.random.default_rng(random_state)
    X_augmented, y_augmented = augment_minority_classes(
        dataset.X_sequences,
        dataset.y,
        class_ids,
        add_jitter,
        augment_factor=EXP2_AUGMENT_FACTOR,
        rng=rng,
        sigma=JITTER_SIGMA_SMALL,
    )
    result = cross_validate_sequences(
        X_augmented,
        y_augmented,
        lambda: build_exp2_model(num_classes=len(dataset.class_names)),
        class_names=dataset.class_names,
        epochs=epochs,
        batch_size=batch_size,
        patience=EXP2_PATIENCE,
        reduce_lr_patience=3,
        n_splits=n_splits,
        random_state=random_state,
        verbose=verbose,
        save_last_model_path=(out / "exp2_last_fold.keras") if out else None,
    )
    result["original_counts"] = class_counts_from_labels(dataset.y, dataset.label_encoder)
    result["augmented_counts"] = class_counts_from_labels(y_augmented, dataset.label_encoder)
    result["augmented_size"] = int(len(y_augmented))
    result["augmented_classes"] = list(EXP2_AUGMENT_CLASSES)
    result["dataset"] = dataset
    return result


def run_exp3(
    path: Optional[Union[str, Path]] = None,
    *,
    output_dir: Optional[Union[str, Path]] = None,
    epochs: int = EXP3_EPOCHS,
    batch_size: int = EXP3_BATCH_SIZE,
    n_splits: int = N_SPLITS,
    random_state: int = RANDOM_STATE,
    verbose: int = 1,
) -> dict[str, Any]:
    """Experience 3: minority jitter + fixed extra samples, then CV."""
    out = Path(output_dir) if output_dir is not None else None
    dataset = prepare_full_dataset(path)
    first_ids = _class_ids(dataset.label_encoder, EXP3_FIRST_AUGMENT_CLASSES)
    rng = np.random.default_rng(random_state)
    X_temp, y_temp = augment_minority_classes(
        dataset.X_sequences,
        dataset.y,
        first_ids,
        add_jitter,
        augment_factor=EXP3_FIRST_AUGMENT_FACTOR,
        rng=rng,
        sigma=JITTER_SIGMA_SMALL,
    )
    extra_map = {
        int(dataset.label_encoder.transform([class_name])[0]): int(n_samples)
        for class_name, n_samples in EXP3_EXTRA_SAMPLES.items()
        if class_name in set(dataset.label_encoder.classes_)
    }
    X_augmented, y_augmented = augment_specific_classes(
        X_temp,
        y_temp,
        extra_map,
        add_jitter,
        rng=rng,
        sigma=JITTER_SIGMA_SMALL,
    )
    result = cross_validate_sequences(
        X_augmented,
        y_augmented,
        lambda: build_exp3_model(num_classes=len(dataset.class_names)),
        class_names=dataset.class_names,
        epochs=epochs,
        batch_size=batch_size,
        patience=EXP3_PATIENCE,
        reduce_lr_patience=3,
        n_splits=n_splits,
        random_state=random_state,
        verbose=verbose,
        save_last_model_path=(out / "exp3_cnn_lstm_last_fold.keras") if out else None,
    )
    result["original_counts"] = class_counts_from_labels(dataset.y, dataset.label_encoder)
    result["augmented_counts"] = class_counts_from_labels(y_augmented, dataset.label_encoder)
    result["augmented_size"] = int(len(y_augmented))
    result["extra_samples"] = dict(EXP3_EXTRA_SAMPLES)
    result["dataset"] = dataset
    return result


def run_exp4(
    path: Optional[Union[str, Path]] = None,
    *,
    output_dir: Optional[Union[str, Path]] = None,
    epochs: int = EXP4_EPOCHS,
    batch_size: int = EXP4_BATCH_SIZE,
    n_splits: int = N_SPLITS,
    random_state: int = RANDOM_STATE,
    verbose: int = 1,
) -> dict[str, Any]:
    """Experience 4: per-fold jitter + time-warp balancing."""
    out = Path(output_dir) if output_dir is not None else None
    dataset = prepare_full_dataset(path)
    rng = np.random.default_rng(random_state)

    def augment_fold(X_train: np.ndarray, y_train: np.ndarray):
        return balance_training_fold(
            X_train,
            y_train,
            excluded_classes=(),
            use_time_warp=True,
            jitter_sigma=JITTER_SIGMA,
            warp_sigma=TIME_WARP_SIGMA,
            rng=rng,
        )

    result = cross_validate_sequences(
        dataset.X_sequences,
        dataset.y,
        lambda: build_exp4_model(num_classes=len(dataset.class_names)),
        class_names=dataset.class_names,
        epochs=epochs,
        batch_size=batch_size,
        patience=EXP4_PATIENCE,
        reduce_lr_patience=3,
        n_splits=n_splits,
        random_state=random_state,
        augment_fn=augment_fold,
        class_weight_mode="auto",
        one_hot=False,
        verbose=verbose,
        save_last_model_path=(out / "exp4_balanced_cnn_lstm_last_fold.keras") if out else None,
    )
    result["original_counts"] = class_counts_from_labels(dataset.y, dataset.label_encoder)
    last_augmented = result.get("last_fold_y_train_augmented")
    result["augmented_counts"] = (
        class_counts_from_labels(last_augmented, dataset.label_encoder)
        if last_augmented is not None
        else {}
    )
    result["dataset"] = dataset
    return result


def run_exp5(
    path: Optional[Union[str, Path]] = None,
    *,
    output_dir: Optional[Union[str, Path]] = None,
    epochs: int = EXP5_EPOCHS,
    batch_size: int = EXP5_BATCH_SIZE,
    n_splits: int = N_SPLITS,
    random_state: int = RANDOM_STATE,
    verbose: int = 1,
    run_shap: bool = False,
    shap_show: bool = False,
) -> dict[str, Any]:
    """Experience 5: per-fold balancing + attention model + optional SHAP."""
    out = Path(output_dir) if output_dir is not None else None
    dataset = prepare_full_dataset(path)
    excluded_ids = _class_ids(dataset.label_encoder, EXP5_EXCLUDED_CLASSES)
    rng = np.random.default_rng(random_state)

    def augment_fold(X_train: np.ndarray, y_train: np.ndarray):
        return balance_training_fold(
            X_train,
            y_train,
            excluded_classes=excluded_ids,
            use_time_warp=True,
            jitter_sigma=JITTER_SIGMA,
            warp_sigma=TIME_WARP_SIGMA,
            rng=rng,
        )

    result = cross_validate_sequences(
        dataset.X_sequences,
        dataset.y,
        lambda: build_exp5_attention_model(num_classes=len(dataset.class_names)),
        class_names=dataset.class_names,
        epochs=epochs,
        batch_size=batch_size,
        patience=EXP5_PATIENCE,
        reduce_lr_patience=3,
        n_splits=n_splits,
        random_state=random_state,
        augment_fn=augment_fold,
        class_weight_mode="auto",
        one_hot=False,
        verbose=verbose,
        save_last_model_path=(out / "exp5_attention_last_fold.keras") if out else None,
    )
    result["original_counts"] = class_counts_from_labels(dataset.y, dataset.label_encoder)
    last_augmented = result.get("last_fold_y_train_augmented")
    result["augmented_counts"] = (
        class_counts_from_labels(last_augmented, dataset.label_encoder)
        if last_augmented is not None
        else {}
    )
    result["excluded_classes"] = list(EXP5_EXCLUDED_CLASSES)
    result["dataset"] = dataset
    result["shap"] = {"available": False, "reason": "SHAP not requested"}
    if run_shap:
        try:
            result["shap"] = run_shap_analysis(
                result["last_model"],
                result["last_fold_X_train_augmented"],
                result["last_fold_X_val"],
                dataset.class_names,
                background_size=EXP5_SHAP_BACKGROUND,
                n_samples=EXP5_SHAP_SAMPLES,
                random_state=random_state,
                show=shap_show,
                output_dir=out,
                prefix="shap_exp5",
            )
        except Exception as exc:  # SHAP/Keras versions can be incompatible
            result["shap"] = {"available": False, "error": str(exc)}
            if verbose >= 1:
                print(f"SHAP explainability skipped: {exc}")
    return result


def evaluate_saved_model(
    model_path: Union[str, Path],
    path: Optional[Union[str, Path]] = None,
    *,
    custom: bool = False,
    verbose: int = 1,
) -> dict[str, Any]:
    """Evaluate a saved Keras model on the full scaled WISDM dataset."""
    dataset = prepare_full_dataset(path)
    try:
        model = load_model(model_path, custom=custom)
    except Exception as exc:
        raise RuntimeError(f"Could not load Keras model {model_path}: {exc}") from exc
    probabilities = model.predict(dataset.X_sequences, verbose=0)
    evaluation = evaluate_predictions(dataset.y, probabilities, dataset.class_names)
    if verbose >= 1:
        print(f"Loaded model: {model_path}")
        print(f"Accuracy: {evaluation['accuracy']:.4f}")
        print(f"Macro F1: {evaluation['f1_macro']:.4f}")
        print("\nClassification report:")
        print(evaluation["classification_report_text"])
    return {
        "model": model,
        "dataset": dataset,
        "evaluation": evaluation,
        "probabilities": probabilities,
        "predictions": evaluation["y_pred"],
        "class_names": dataset.class_names,
    }


def describe_dry_run(experience: str, path: Optional[Union[str, Path]] = None) -> dict[str, Any]:
    """Load/validate data and report the planned experiment without Keras."""
    info = inspect_dataset(path)
    plan = {
        "experience": experience,
        "dataset": info,
    }
    if experience == "exp1-smote":
        plan["description"] = (
            f"SMOTE + residual CNN-LSTM CV: {N_SPLITS} folds, epochs={EXP1_SMOTE_EPOCHS}, "
            f"batch_size={EXP1_SMOTE_BATCH_SIZE}"
        )
    elif experience == "exp1-holdout":
        plan["description"] = (
            f"Simple CNN-LSTM holdout (epochs={EXP1_SIMPLE_EPOCHS}) and CNN-BiLSTM "
            f"holdout (epochs={EXP1_BILSTM_EPOCHS}, stratified 80/20)"
        )
    elif experience == "exp2":
        plan["description"] = (
            f"Jitter {EXP2_AUGMENT_CLASSES} x{EXP2_AUGMENT_FACTOR}, then 5-fold CV, "
            f"epochs={EXP2_EPOCHS}, batch_size={EXP2_BATCH_SIZE}"
        )
    elif experience == "exp3":
        plan["description"] = (
            f"Minority jitter {EXP3_FIRST_AUGMENT_CLASSES} x{EXP3_FIRST_AUGMENT_FACTOR}, "
            f"extra={EXP3_EXTRA_SAMPLES}, then 5-fold CV, epochs={EXP3_EPOCHS}"
        )
    elif experience == "exp4":
        plan["description"] = (
            "Per-fold jitter + time-warp balancing, 5-fold CV, "
            f"epochs={EXP4_EPOCHS}, batch_size={EXP4_BATCH_SIZE}"
        )
    elif experience == "exp5":
        plan["description"] = (
            "Per-fold jitter + time-warp balancing with excluded classes "
            f"{EXP5_EXCLUDED_CLASSES}, CNN-LSTM + attention, 5-fold CV, epochs={EXP5_EPOCHS}"
        )
    else:
        plan["description"] = experience
    return plan
