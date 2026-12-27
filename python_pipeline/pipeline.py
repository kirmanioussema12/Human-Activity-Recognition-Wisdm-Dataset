"""Command-line pipeline connecting the five WISDM HAR notebooks."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Optional, Sequence

if __package__ in (None, ""):
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from python_pipeline.config import (
        DEFAULT_DATA_PATH,
        DEFAULT_EXISTING_MODEL,
        EXP1_BILSTM_BATCH_SIZE,
        EXP1_BILSTM_EPOCHS,
        EXP1_SIMPLE_BATCH_SIZE,
        EXP1_SIMPLE_EPOCHS,
        EXP1_SMOTE_BATCH_SIZE,
        EXP1_SMOTE_EPOCHS,
        EXP2_BATCH_SIZE,
        EXP2_EPOCHS,
        EXP3_BATCH_SIZE,
        EXP3_EPOCHS,
        EXP4_BATCH_SIZE,
        EXP4_EPOCHS,
        EXP5_BATCH_SIZE,
        EXP5_EPOCHS,
        N_SPLITS,
        RANDOM_STATE,
    )
    from python_pipeline.data_loading import inspect_dataset
    from python_pipeline.evaluation import (
        plot_class_distribution,
        plot_confusion_matrix,
    )
    from python_pipeline.training import (
        describe_dry_run,
        evaluate_saved_model,
        run_exp1_holdout,
        run_exp1_smote,
        run_exp2,
        run_exp3,
        run_exp4,
        run_exp5,
    )
else:
    from .config import (
        DEFAULT_DATA_PATH,
        DEFAULT_EXISTING_MODEL,
        EXP1_BILSTM_BATCH_SIZE,
        EXP1_BILSTM_EPOCHS,
        EXP1_SIMPLE_BATCH_SIZE,
        EXP1_SIMPLE_EPOCHS,
        EXP1_SMOTE_BATCH_SIZE,
        EXP1_SMOTE_EPOCHS,
        EXP2_BATCH_SIZE,
        EXP2_EPOCHS,
        EXP3_BATCH_SIZE,
        EXP3_EPOCHS,
        EXP4_BATCH_SIZE,
        EXP4_EPOCHS,
        EXP5_BATCH_SIZE,
        EXP5_EPOCHS,
        N_SPLITS,
        RANDOM_STATE,
    )
    from .data_loading import inspect_dataset
    from .evaluation import plot_class_distribution, plot_confusion_matrix
    from .training import (
        describe_dry_run,
        evaluate_saved_model,
        run_exp1_holdout,
        run_exp1_smote,
        run_exp2,
        run_exp3,
        run_exp4,
        run_exp5,
    )


TASK_CHOICES = [
    "inspect",
    "exp1-smote",
    "exp1-holdout",
    "exp2",
    "exp3",
    "exp4",
    "exp5",
    "evaluate-model",
    "all",
]
TRAINING_TASKS = ["exp1-smote", "exp1-holdout", "exp2", "exp3", "exp4", "exp5"]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Modular translation of the WISDM HAR notebooks: SMOTE CV, simple "
            "CNN-LSTM/CNN-BiLSTM holdouts, jitter/time-warp augmentation, "
            "residual CNN-LSTM, attention model, optional SHAP, and saved-model "
            "evaluation. Existing notebooks and files are never modified."
        )
    )
    parser.add_argument(
        "--task",
        nargs="+",
        choices=TASK_CHOICES,
        default=["all"],
        help="Task(s) to run (default: all experiments plus inspect).",
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=DEFAULT_DATA_PATH,
        help="Path to WISDM_cleaned.csv or raw WISDM.csv.",
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        default=None,
        help="Saved Keras model for evaluate-model (default: existing HAR.keras).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Optional NEW directory for generated models/resampled CSV/plots.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="Optional override for the selected experiment's epoch count.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Optional override for the selected experiment's batch size.",
    )
    parser.add_argument("--folds", type=int, default=N_SPLITS)
    parser.add_argument("--random-state", type=int, default=RANDOM_STATE)
    parser.add_argument("--run-shap", action="store_true", help="Run SHAP for exp5.")
    parser.add_argument("--show-plots", action="store_true")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate data and print the experiment plan without importing Keras.",
    )
    return parser


def _resolve_tasks(task_args: Sequence[str], model_path: Optional[Path]) -> list[str]:
    if "all" in task_args:
        tasks = ["inspect", *TRAINING_TASKS]
        if model_path is not None:
            tasks.append("evaluate-model")
        return tasks
    return list(task_args)


def _print_inspect(args: argparse.Namespace) -> None:
    info = inspect_dataset(args.data)
    print("=" * 70)
    print("WISDM DATASET INSPECTION")
    print("=" * 70)
    print(f"Path: {info['path']}")
    print(f"Shape: {info['shape']} ({info['num_features']} sequence features + class)")
    print(f"Classes: {info['classes']}")
    print("Class counts:")
    for name, count in sorted(info["class_counts"].items()):
        print(f"  {name:12s}: {count}")


def _print_fold_summary(result: dict[str, Any]) -> None:
    print(f"Folds: {len(result['folds'])}")
    print(
        f"Macro F1: {result['f1_mean']:.4f} +/- {result['f1_std']:.4f}"
    )
    print(
        f"Accuracy: {result['accuracy_mean']:.4f} +/- {result['accuracy_std']:.4f}"
    )
    last_fold = result["folds"][-1]
    print(f"Last fold train size (original -> augmented): "
          f"{last_fold['original_train_size']} -> {last_fold['augmented_train_size']}")
    print("\nLast-fold classification report:")
    print(last_fold["classification_report_text"])
    if result.get("saved_model_path"):
        print(f"Saved last-fold model: {result['saved_model_path']}")


def _save_plots_for_cv(
    task: str,
    result: dict[str, Any],
    examples: Optional[dict[str, Any]],
    *,
    out: Optional[Path],
    show: bool,
) -> None:
    if out is None and not show:
        return
    plots_dir = (out / "plots") if out is not None else None
    if "original_counts" in result:
        plot_class_distribution(
            result["original_counts"],
            title=f"{task}: original class distribution",
            show=show,
            save_path=(plots_dir / f"{task}_original_distribution.png") if plots_dir else None,
        )
    if result.get("augmented_counts"):
        plot_class_distribution(
            result["augmented_counts"],
            title=f"{task}: augmented/balanced class distribution",
            show=show,
            save_path=(plots_dir / f"{task}_augmented_distribution.png") if plots_dir else None,
        )
    if result.get("folds"):
        last_fold = result["folds"][-1]
        plot_confusion_matrix(
            last_fold["confusion_matrix"],
            result["class_names"],
            title=f"{task}: last-fold confusion matrix",
            show=show,
            save_path=(plots_dir / f"{task}_confusion_matrix.png") if plots_dir else None,
        )


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    tasks = _resolve_tasks(args.task, args.model_path)
    failed: list[str] = []

    for task in tasks:
        print("\n" + "=" * 70)
        print(task.upper())
        print("=" * 70)
        try:
            if task == "inspect":
                _print_inspect(args)
                continue

            if args.dry_run:
                if task == "evaluate-model":
                    from python_pipeline.data_loading import inspect_dataset as _inspect

                    info = _inspect(args.data)
                    model_path = args.model_path or DEFAULT_EXISTING_MODEL
                    print(
                        f"Dry run: loaded {info['num_samples']} samples; would evaluate "
                        f"{model_path} (exists={model_path.exists()})."
                    )
                else:
                    plan = describe_dry_run(task, args.data)
                    print(f"Dataset: {plan['dataset']['shape']} classes={plan['dataset']['class_counts']}")
                    print(f"Plan: {plan['description']}")
                continue

            out = (args.output_dir / task) if args.output_dir is not None else None
            if task == "evaluate-model":
                model_path = args.model_path or DEFAULT_EXISTING_MODEL
                result = evaluate_saved_model(
                    model_path, args.data, custom=("attention" in model_path.name.lower())
                )
                if out is not None or args.show_plots:
                    plots_dir = (out / "plots") if out is not None else None
                    plot_confusion_matrix(
                        result["evaluation"]["confusion_matrix"],
                        result["class_names"],
                        title=f"Saved model evaluation: {model_path.name}",
                        show=args.show_plots,
                        save_path=(plots_dir / "saved_model_confusion_matrix.png") if plots_dir else None,
                    )
                continue

            if task == "exp1-holdout":
                simple_epochs = args.epochs if args.epochs is not None else EXP1_SIMPLE_EPOCHS
                bilstm_epochs = args.epochs if args.epochs is not None else EXP1_BILSTM_EPOCHS
                result = run_exp1_holdout(
                    args.data,
                    output_dir=out,
                    simple_epochs=simple_epochs,
                    bilstm_epochs=bilstm_epochs,
                    batch_size=args.batch_size,
                    random_state=args.random_state,
                )
                print(f"Original class counts: {result['original_counts']}")
                for variant in ("simple", "bilstm"):
                    item = result[variant]
                    ev = item["evaluation"]
                    print(
                        f"{variant}: accuracy={ev['accuracy']:.4f}, "
                        f"macro_f1={ev['f1_macro']:.4f}, "
                        f"train/test={item['train_size']}/{item['test_size']}"
                    )
                    if item.get("saved_model_path"):
                        print(f"  saved model: {item['saved_model_path']}")
                if out is not None or args.show_plots:
                    plots_dir = (out / "plots") if out is not None else None
                    plot_class_distribution(
                        result["original_counts"],
                        title="exp1-holdout: original class distribution",
                        show=args.show_plots,
                        save_path=(plots_dir / "class_distribution.png") if plots_dir else None,
                    )
                    for variant in ("simple", "bilstm"):
                        ev = result[variant]["evaluation"]
                        plot_confusion_matrix(
                            ev["confusion_matrix"],
                            result["class_names"],
                            title=f"exp1-holdout {variant} confusion matrix",
                            show=args.show_plots,
                            save_path=(plots_dir / f"{variant}_confusion_matrix.png") if plots_dir else None,
                        )
                continue

            if task == "exp1-smote":
                result = run_exp1_smote(
                    args.data,
                    output_dir=out,
                    epochs=args.epochs if args.epochs is not None else EXP1_SMOTE_EPOCHS,
                    batch_size=args.batch_size if args.batch_size is not None else EXP1_SMOTE_BATCH_SIZE,
                    n_splits=args.folds,
                    random_state=args.random_state,
                )
                print(f"Original class counts: {result['original_counts']}")
                print(f"SMOTE class counts: {result['augmented_counts']}")
                _print_fold_summary(result)
                if result.get("saved_resampled_csv"):
                    print(f"Saved resampled CSV: {result['saved_resampled_csv']}")
                _save_plots_for_cv(task, result, None, out=out, show=args.show_plots)
                continue

            runner_map = {
                "exp2": (run_exp2, EXP2_EPOCHS, EXP2_BATCH_SIZE),
                "exp3": (run_exp3, EXP3_EPOCHS, EXP3_BATCH_SIZE),
                "exp4": (run_exp4, EXP4_EPOCHS, EXP4_BATCH_SIZE),
                "exp5": (run_exp5, EXP5_EPOCHS, EXP5_BATCH_SIZE),
            }
            runner, default_epochs, default_batch = runner_map[task]
            kwargs: dict[str, Any] = {
                "output_dir": out,
                "epochs": args.epochs if args.epochs is not None else default_epochs,
                "batch_size": args.batch_size if args.batch_size is not None else default_batch,
                "n_splits": args.folds,
                "random_state": args.random_state,
            }
            if task == "exp5":
                kwargs["run_shap"] = args.run_shap
                kwargs["shap_show"] = args.show_plots
            result = runner(args.data, **kwargs)
            print(f"Original class counts: {result['original_counts']}")
            if result.get("augmented_counts"):
                print(f"Augmented/balanced class counts: {result['augmented_counts']}")
            if result.get("augmented_size"):
                print(f"Augmented dataset size: {result['augmented_size']}")
            if result.get("extra_samples"):
                print(f"Extra per-class samples: {result['extra_samples']}")
            if result.get("excluded_classes"):
                print(f"Excluded from augmentation: {result['excluded_classes']}")
            _print_fold_summary(result)
            if task == "exp5":
                shap_info = result.get("shap", {})
                if shap_info.get("available"):
                    print(
                        f"SHAP completed for {len(shap_info.get('saved_plots', []))} saved plots."
                    )
                else:
                    print(f"SHAP not available: {shap_info.get('error') or shap_info.get('reason')}")
            _save_plots_for_cv(task, result, None, out=out, show=args.show_plots)
        except (FileNotFoundError, ValueError, RuntimeError, ImportError) as exc:
            print(f"Task '{task}' failed: {exc}")
            failed.append(task)

    if failed:
        print(f"\nFailed task(s): {', '.join(failed)}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
