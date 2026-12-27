"""Modular Python translation of the five WISDM HAR notebooks.

Covered notebooks:
- ``experience1/smote+class_weightning.ipynb``: SMOTE CV, simple CNN-LSTM
  holdout, and CNN-BiLSTM holdout.
- ``experience2.ipynb``: jitter augmentation of Downstairs/Upstairs.
- ``experience3.ipynb``: jitter augmentation of three classes plus
  class-specific extra samples and saved-model evaluation.
- ``experience4.ipynb``: per-fold jitter + time-warp balancing.
- ``experience5.ipynb``: per-fold balancing + attention model + optional SHAP.

Existing notebooks, ``class_balance.py``, ``experience2/``, ``experience3/``,
``HAR.keras``, and every CSV/image under ``Data_WISDM/`` are left untouched.
Data loading is configurable; generated files are written only to an explicit
``--output-dir``.
"""

__all__ = [
    "config",
    "data_loading",
    "preprocessing",
    "augmentation",
    "models",
    "evaluation",
    "training",
    "pipeline",
]
