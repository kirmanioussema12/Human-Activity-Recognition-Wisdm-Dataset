"""Lazy TensorFlow/Keras model builders for WISDM experiences 1-5."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional, Union

from .config import NUM_AXES, TIMESTEPS


def _keras():
    try:
        from tensorflow import keras

        return keras
    except ImportError:
        try:
            import keras  # type: ignore

            return keras
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError(
                "TensorFlow/Keras is required to build or run WISDM HAR models: "
                "pip install tensorflow"
            ) from exc


def build_cnn_lstm_residual_model(
    input_shape: tuple[int, int] = (TIMESTEPS, NUM_AXES),
    num_classes: int = 6,
    *,
    kernel_size: int = 5,
    first_filters: int = 64,
    second_filters: int = 128,
    lstm_units: int = 128,
    dense_units: int = 128,
    conv_dropout: float = 0.2,
    residual_dropout: Optional[float] = None,
    post_cnn_dropout: Optional[float] = None,
    lstm_dropout: Optional[float] = None,
    dense_dropout: Optional[float] = None,
    l2_value: float = 0.01,
    model_name: str = "cnn_lstm_residual",
):
    """Build the residual CNN-LSTM used by experiences 1 (SMOTE), 2, 3, and 4."""
    keras = _keras()
    layers = keras.layers
    l2 = keras.regularizers.l2(l2_value)

    res_drop = conv_dropout if residual_dropout is None else residual_dropout
    post_drop = conv_dropout if post_cnn_dropout is None else post_cnn_dropout
    lstm_drop = conv_dropout if lstm_dropout is None else lstm_dropout
    dense_drop = lstm_drop if dense_dropout is None else dense_dropout

    inputs = keras.Input(shape=input_shape, name="input")
    x = layers.Conv1D(
        first_filters,
        kernel_size,
        padding="same",
        activation="relu",
        kernel_regularizer=l2,
        name="conv_block1",
    )(inputs)
    x = layers.BatchNormalization(name="bn_block1")(x)
    x = layers.Dropout(conv_dropout, name="drop_block1")(x)

    residual = layers.Conv1D(
        first_filters,
        kernel_size,
        padding="same",
        activation="relu",
        kernel_regularizer=l2,
        name="conv_residual",
    )(x)
    residual = layers.BatchNormalization(name="bn_residual")(residual)
    x = layers.Add(name="residual_add")([x, residual])
    x = layers.Dropout(res_drop, name="drop_residual")(x)

    x = layers.Conv1D(
        second_filters,
        kernel_size,
        padding="same",
        activation="relu",
        kernel_regularizer=l2,
        name="conv_block2",
    )(x)
    x = layers.BatchNormalization(name="bn_block2")(x)
    x = layers.Dropout(post_drop, name="drop_block2")(x)

    x = layers.LSTM(
        lstm_units,
        return_sequences=False,
        kernel_regularizer=l2,
        name="lstm",
    )(x)
    x = layers.Dropout(lstm_drop, name="drop_lstm")(x)

    x = layers.Dense(
        dense_units,
        activation="relu",
        kernel_regularizer=l2,
        name="dense_features",
    )(x)
    x = layers.Dropout(dense_drop, name="drop_dense")(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="class_probs")(x)

    model = keras.Model(inputs, outputs, name=model_name)
    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def build_exp1_smote_model(num_classes: int = 6, input_shape: tuple[int, int] = (TIMESTEPS, NUM_AXES)):
    """Residual CNN-LSTM from experience 1's SMOTE experiment."""
    return build_cnn_lstm_residual_model(
        input_shape=input_shape,
        num_classes=num_classes,
        kernel_size=3,
        second_filters=128,
        lstm_units=64,
        dense_units=64,
        conv_dropout=0.3,
        residual_dropout=0.3,
        post_cnn_dropout=0.3,
        lstm_dropout=0.4,
        dense_dropout=0.4,
        model_name="exp1_smote_cnn_lstm",
    )


def build_exp2_model(num_classes: int = 6, input_shape: tuple[int, int] = (TIMESTEPS, NUM_AXES)):
    """Residual CNN-LSTM from experience 2 (kernel 5, 128/128 units)."""
    return build_cnn_lstm_residual_model(
        input_shape=input_shape,
        num_classes=num_classes,
        kernel_size=5,
        second_filters=128,
        lstm_units=128,
        dense_units=128,
        conv_dropout=0.2,
        model_name="exp2_cnn_lstm",
    )


def build_exp3_model(num_classes: int = 6, input_shape: tuple[int, int] = (TIMESTEPS, NUM_AXES)):
    """Residual CNN-LSTM from experience 3 (same architecture as exp2)."""
    return build_cnn_lstm_residual_model(
        input_shape=input_shape,
        num_classes=num_classes,
        kernel_size=5,
        second_filters=128,
        lstm_units=128,
        dense_units=128,
        conv_dropout=0.2,
        model_name="exp3_cnn_lstm",
    )


def build_exp4_model(num_classes: int = 6, input_shape: tuple[int, int] = (TIMESTEPS, NUM_AXES)):
    """Residual CNN-LSTM from experience 4 (64/64 units, stronger dropout)."""
    return build_cnn_lstm_residual_model(
        input_shape=input_shape,
        num_classes=num_classes,
        kernel_size=5,
        second_filters=64,
        lstm_units=64,
        dense_units=64,
        conv_dropout=0.25,
        residual_dropout=0.25,
        post_cnn_dropout=0.3,
        lstm_dropout=0.3,
        dense_dropout=0.3,
        model_name="exp4_balanced_cnn_lstm",
    )


def make_attention_layer_class():
    """Create the experience-5 attention Layer subclass after Keras import."""
    keras = _keras()

    class Attention(keras.layers.Layer):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)

        def build(self, input_shape):
            self.W = self.add_weight(
                name="att_weight",
                shape=(int(input_shape[-1]), 1),
                initializer="glorot_uniform",
                trainable=True,
            )
            self.b = self.add_weight(
                name="att_bias",
                shape=(int(input_shape[1]), 1),
                initializer="zeros",
                trainable=True,
            )
            super().build(input_shape)

        def call(self, x):
            if hasattr(keras, "ops") and hasattr(keras.ops, "matmul"):
                ops = keras.ops
                e = ops.tanh(ops.matmul(x, self.W) + self.b)
                e = ops.squeeze(e, axis=-1)
                alpha = ops.softmax(e)
                alpha = ops.expand_dims(alpha, axis=-1)
                return ops.sum(alpha * x, axis=1)
            import tensorflow as tf

            e = tf.math.tanh(tf.linalg.matmul(x, self.W) + self.b)
            e = tf.squeeze(e, axis=-1)
            alpha = tf.nn.softmax(e)
            alpha = tf.expand_dims(alpha, axis=-1)
            return tf.reduce_sum(alpha * x, axis=1)

        def compute_output_shape(self, input_shape):
            return (input_shape[0], input_shape[-1])

    Attention.__name__ = "Attention"
    return Attention


def build_exp5_attention_model(
    num_classes: int = 6,
    input_shape: tuple[int, int] = (TIMESTEPS, NUM_AXES),
):
    """Residual CNN-LSTM with temporal attention from experience 5."""
    keras = _keras()
    layers = keras.layers
    l2 = keras.regularizers.l2(0.01)
    Attention = make_attention_layer_class()

    inputs = keras.Input(shape=input_shape, name="input")
    x = layers.Conv1D(
        64, 5, padding="same", activation="relu", kernel_regularizer=l2, name="conv_block1"
    )(inputs)
    x = layers.BatchNormalization(name="bn_block1")(x)
    x = layers.Dropout(0.25, name="drop_block1")(x)

    residual = layers.Conv1D(
        64, 5, padding="same", activation="relu", kernel_regularizer=l2, name="conv_residual"
    )(x)
    residual = layers.BatchNormalization(name="bn_residual")(residual)
    x = layers.Add(name="residual_add")([x, residual])
    x = layers.Dropout(0.25, name="drop_residual")(x)

    x = layers.Conv1D(
        64, 5, padding="same", activation="relu", kernel_regularizer=l2, name="conv_block2"
    )(x)
    x = layers.BatchNormalization(name="bn_block2")(x)
    x = layers.Dropout(0.3, name="drop_block2")(x)

    x = layers.LSTM(
        64, return_sequences=True, kernel_regularizer=l2, name="lstm"
    )(x)
    x = layers.Dropout(0.3, name="drop_lstm")(x)

    x = Attention(name="attention")(x)
    x = layers.Dense(
        64, activation="relu", kernel_regularizer=l2, name="dense_features"
    )(x)
    x = layers.Dropout(0.3, name="drop_dense")(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="class_probs")(x)

    model = keras.Model(inputs, outputs, name="exp5_cnn_lstm_attention")
    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def build_exp1_simple_cnn_lstm_model(
    num_classes: int = 6,
    input_shape: tuple[int, int] = (TIMESTEPS, NUM_AXES),
):
    """Sequential CNN-LSTM from experience 1 cell 13 (categorical loss)."""
    keras = _keras()
    layers = keras.layers
    inputs = keras.Input(shape=input_shape, name="input")
    x = layers.Conv1D(64, 3, activation="relu", name="conv")(inputs)
    x = layers.MaxPooling1D(pool_size=2, name="pool")(x)
    x = layers.Dropout(0.3, name="drop_conv")(x)
    x = layers.LSTM(100, return_sequences=False, name="lstm")(x)
    x = layers.Dropout(0.3, name="drop_lstm")(x)
    x = layers.Dense(100, activation="relu", name="dense_features")(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="class_probs")(x)
    model = keras.Model(inputs, outputs, name="exp1_simple_cnn_lstm")
    model.compile(
        loss="categorical_crossentropy",
        optimizer="adam",
        metrics=["accuracy"],
    )
    return model


def build_exp1_cnn_bilstm_model(
    num_classes: int = 6,
    input_shape: tuple[int, int] = (TIMESTEPS, NUM_AXES),
):
    """CNN-BiLSTM with normalization/jitter from experience 1 cell 15."""
    keras = _keras()
    layers = keras.layers
    inputs = keras.Input(shape=input_shape, name="input")
    x = layers.Conv1D(64, 3, activation="relu", name="conv1")(inputs)
    x = layers.BatchNormalization(name="bn1")(x)
    x = layers.Conv1D(64, 3, activation="relu", name="conv2")(x)
    x = layers.BatchNormalization(name="bn2")(x)
    x = layers.MaxPooling1D(2, name="pool")(x)
    x = layers.Dropout(0.4, name="drop_conv")(x)
    x = layers.Bidirectional(
        layers.LSTM(100, return_sequences=False, name="lstm"), name="bilstm"
    )(x)
    x = layers.Dropout(0.4, name="drop_bilstm")(x)
    x = layers.Dense(100, activation="relu", name="dense_features")(x)
    x = layers.Dropout(0.4, name="drop_dense")(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="class_probs")(x)
    model = keras.Model(inputs, outputs, name="exp1_cnn_bilstm")
    model.compile(
        loss="categorical_crossentropy",
        optimizer="adam",
        metrics=["accuracy"],
    )
    return model


def custom_objects() -> dict[str, Any]:
    """Custom layer registry needed when loading a saved attention model."""
    return {"Attention": make_attention_layer_class()}


def save_model(model: Any, output_path: Union[str, Path]) -> Path:
    """Save a Keras model to an explicit path (only called from --output-dir)."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    model.save(str(path))
    return path


def load_model(
    model_path: Union[str, Path],
    *,
    custom: bool = False,
):
    """Load a saved Keras model, optionally registering the Attention layer."""
    keras = _keras()
    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError(f"Could not find saved model {path}.")
    objects = custom_objects() if custom or "attention" in path.name.lower() else None
    return keras.models.load_model(str(path), custom_objects=objects)
