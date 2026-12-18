"""Model factories: the configurable custom CNN (A, B, E3-E9), the MobileNetV2
reference (C), the inference wrapper, and analytic architecture checks.

All models take raw RGB in [0, 255] (float32), apply augmentation (training
only) BEFORE rescaling, and output a single float32 LOGIT z with
P(Dog | x) = sigmoid(z). Training uses BinaryCrossentropy(from_logits=True);
``with_sigmoid`` builds the probability model used by the demo.
"""
from __future__ import annotations

import inspect

import keras
import numpy as np
import pandas as pd
from keras import layers, regularizers

from src import config as C


# ---------------------------------------------------------------------------
# Precision policy
# ---------------------------------------------------------------------------
def set_precision_policy(mixed: bool | None = None) -> str:
    """Set the global Keras dtype policy (mixed_float16 on GPU by default)."""
    mixed = C.MIXED_PRECISION if mixed is None else mixed
    name = "mixed_float16" if mixed else "float32"
    keras.mixed_precision.set_global_policy(name)
    return name


# ---------------------------------------------------------------------------
# Augmentation (inside the model, before Rescaling, value range 0-255)
# ---------------------------------------------------------------------------
def _accepts(cls, arg: str) -> bool:
    return arg in inspect.signature(cls.__init__).parameters


def build_augmentation() -> keras.Sequential:
    """Training-only augmentation; every layer is identity at inference.

    Layers run in float32 so the 0-255 arithmetic is exact under
    mixed precision. Values (justified in the report, Section Architecture):
    horizontal flip; rotation +-10 deg; zoom +-10%; additive brightness
    +-20% of the value range; contrast factor in [0.8, 1.2]. No vertical flip.
    """
    contrast_kwargs = {"value_range": (0, 255)} if _accepts(layers.RandomContrast, "value_range") else {}
    return keras.Sequential([
        layers.RandomFlip("horizontal", dtype="float32", name="aug_flip"),
        layers.RandomRotation(C.AUG_ROTATION, fill_mode="reflect", dtype="float32",
                              name="aug_rotation"),
        layers.RandomZoom(C.AUG_ZOOM, fill_mode="reflect", dtype="float32", name="aug_zoom"),
        layers.RandomBrightness(C.AUG_BRIGHTNESS, value_range=(0, 255), dtype="float32",
                                name="aug_brightness"),
        layers.RandomContrast(C.AUG_CONTRAST, dtype="float32", name="aug_contrast",
                              **contrast_kwargs),
    ], name="augment")


def _input() -> keras.KerasTensor:
    return keras.Input((C.IMG_SIZE, C.IMG_SIZE, 3), dtype="float32", name="image")


# ---------------------------------------------------------------------------
# Custom CNN factory (A, B, E3-E9)
# ---------------------------------------------------------------------------
def build_custom_cnn(n_blocks: int = 4, filters: tuple[int, ...] | None = None,
                     use_bn: bool = True, dropout: float = 0.5, l2: float = 1e-4,
                     augment: bool = True, name: str = "custom_cnn") -> keras.Model:
    """Block k: Conv2D 3x3 'same' (bias only without BN) -> [BN] -> ReLU -> MaxPool 2x2.

    Head: GAP -> [Dropout] -> Dense(1) logit (float32). Coupled L2 = l2 * sum(w^2)
    on conv and dense kernels only (not on biases or BN parameters).
    """
    filters = tuple(filters or C.FILTERS[n_blocks])
    if len(filters) != n_blocks:
        raise ValueError("len(filters) must equal n_blocks")
    reg = regularizers.L2(l2) if l2 and l2 > 0 else None
    inputs = _input()
    x = build_augmentation()(inputs) if augment else inputs
    x = layers.Rescaling(1.0 / 255.0, dtype="float32", name="rescale")(x)
    for k, f in enumerate(filters, start=1):
        x = layers.Conv2D(f, C.CONV_KERNEL, padding="same", use_bias=not use_bn,
                          kernel_regularizer=reg, name=f"block{k}_conv")(x)
        if use_bn:
            x = layers.BatchNormalization(momentum=C.BN_MOMENTUM, epsilon=C.BN_EPSILON,
                                          name=f"block{k}_bn")(x)
        x = layers.ReLU(name=f"block{k}_relu")(x)
        x = layers.MaxPooling2D(C.POOL_SIZE, name=f"block{k}_pool")(x)
    x = layers.GlobalAveragePooling2D(name="gap")(x)
    if dropout and dropout > 0:
        x = layers.Dropout(dropout, name="dropout")(x)
    logit = layers.Dense(1, kernel_regularizer=reg, dtype="float32", name="logit")(x)
    return keras.Model(inputs, logit, name=name)


# ---------------------------------------------------------------------------
# MobileNetV2 reference (C)
# ---------------------------------------------------------------------------
def build_mobilenetv2(dropout: float | None = None, augment: bool = True,
                      weights: str | None = "imagenet") -> tuple[keras.Model, keras.Model]:
    """ImageNet MobileNetV2 (include_top=False, 160x160) + GAP -> Dropout -> Dense(1).

    ``preprocess_input`` for MobileNetV2 is x / 127.5 - 1; it is implemented as
    an identical ``Rescaling(1/127.5, offset=-1)`` layer so the saved model
    contains no Lambda layer (safe deserialisation). The base is called with
    ``training=False`` so its BN layers always use their ImageNet statistics,
    in both phases. Returns (model, base).
    """
    dropout = C.MNV2_DROPOUT if dropout is None else dropout
    inputs = _input()
    x = build_augmentation()(inputs) if augment else inputs
    x = layers.Rescaling(1.0 / 127.5, offset=-1.0, dtype="float32", name="mnv2_preprocess")(x)
    base = keras.applications.MobileNetV2(input_shape=(C.IMG_SIZE, C.IMG_SIZE, 3),
                                          alpha=C.MNV2_ALPHA, include_top=False,
                                          weights=weights)
    base.trainable = False
    x = base(x, training=False)
    x = layers.GlobalAveragePooling2D(name="gap")(x)
    x = layers.Dropout(dropout, name="dropout")(x)
    logit = layers.Dense(1, dtype="float32", name="logit")(x)
    return keras.Model(inputs, logit, name="mobilenetv2_ref"), base


def unfreeze_top(base: keras.Model, n_layers: int | None = None) -> int:
    """Phase 2: make only the top ``n_layers`` of the base trainable."""
    n_layers = C.MNV2_UNFREEZE_TOP if n_layers is None else n_layers
    base.trainable = True
    for layer in base.layers[:-n_layers]:
        layer.trainable = False
    return sum(int(np.prod(w.shape)) for w in base.trainable_weights)


# ---------------------------------------------------------------------------
# Experiment resolution and inference wrapper
# ---------------------------------------------------------------------------
def resolve_config(cfg: dict) -> dict:
    """Replace 'frozen' placeholders with the frozen hyperparameters."""
    out = dict(cfg)
    if out["kind"] == "mnv2":                 # C has its own fixed two-phase protocol
        out["lr"] = [C.MNV2_PHASE1_LR, C.MNV2_PHASE2_LR]
        out["dropout"] = C.MNV2_DROPOUT
        return out
    if out.get("dropout") == "frozen":
        out["dropout"] = C.resolved_dropout()
    lr = out.get("lr", "frozen")
    if lr == "frozen":
        out["lr"] = C.resolved_lr()
    elif lr == "frozen/3":
        out["lr"] = C.resolved_lr() / C.LR_DIAGNOSTIC_DIVISOR
    return out


def build_from_config(cfg: dict, name: str = "model") -> tuple[keras.Model, keras.Model | None]:
    """Build (model, base_or_None) from a resolved experiment configuration."""
    if cfg["kind"] == "mnv2":
        return build_mobilenetv2(augment=cfg.get("augment", True))
    return build_custom_cnn(n_blocks=cfg["n_blocks"], use_bn=cfg["use_bn"],
                            dropout=cfg["dropout"], l2=cfg["l2"],
                            augment=cfg["augment"], name=name), None


def with_sigmoid(model: keras.Model) -> keras.Model:
    """Inference model returning P(Dog) = sigmoid(logit), shape (N, 1)."""
    p = layers.Activation("sigmoid", dtype="float32", name="p_dog")(model.output)
    return keras.Model(model.input, p, name=f"{model.name}_prob")


def get_base(model: keras.Model) -> keras.Model | None:
    """Return the nested MobileNetV2 base of model C (None for custom CNNs)."""
    for layer in model.layers:
        if isinstance(layer, keras.Model) and layer.name != "augment":
            return layer
    return None


def gradcam_layer_name(model: keras.Model) -> str:
    """Name of the last convolutional feature map used for Grad-CAM.

    Custom CNN: ``block{n}_relu`` (20x20 at 160 px for 4 blocks; this is the
    map BEFORE the last pooling). Model C: the base output ``out_relu``
    (5x5x1280 at 160 px).
    """
    relus = [l.name for l in model.layers if l.name.endswith("_relu") and l.name.startswith("block")]
    if relus:
        return relus[-1]
    base = get_base(model)
    if base is None:
        raise ValueError("No Grad-CAM layer found")
    return base.name


# ---------------------------------------------------------------------------
# Analytic checks: layer table, receptive field, MACs
# ---------------------------------------------------------------------------
def layer_table(model: keras.Model) -> pd.DataFrame:
    """Per-layer output shape, parameters, theoretical receptive field, MACs."""
    rows, rf, jump = [], 1, 1
    for layer in model.layers:
        if layer.name == "augment":
            continue
        out_shape = tuple(layer.output.shape)
        macs = 0
        if isinstance(layer, layers.Conv2D):
            k = layer.kernel_size[0]
            rf += (k - 1) * jump
            cin = layer.input.shape[-1]
            macs = out_shape[1] * out_shape[2] * k * k * cin * layer.filters
        elif isinstance(layer, layers.MaxPooling2D):
            rf += (layer.pool_size[0] - 1) * jump
            jump *= layer.strides[0]
        elif isinstance(layer, layers.Dense):
            macs = layer.input.shape[-1] * layer.units
        trainable = sum(int(np.prod(w.shape)) for w in layer.trainable_weights)
        total = sum(int(np.prod(w.shape)) for w in layer.weights)
        rows.append(dict(layer=layer.name, type=type(layer).__name__,
                         output_shape=str(out_shape[1:]), params=total,
                         trainable=trainable, non_trainable=total - trainable,
                         receptive_field_px=rf if isinstance(layer, (layers.Conv2D, layers.MaxPooling2D,
                                                                    layers.BatchNormalization, layers.ReLU)) else "",
                         macs=macs))
    return pd.DataFrame(rows)


def theoretical_rf(n_blocks: int) -> int:
    """RF of the last conv layer for n blocks of conv3x3(s1) + maxpool2x2(s2)."""
    rf, jump = 1, 1
    for k in range(n_blocks):
        rf += 2 * jump            # conv 3x3
        if k < n_blocks - 1:
            rf += jump            # pool 2x2 (before the next conv)
            jump *= 2
    return rf


def count_macs(model: keras.Model) -> int:
    """Multiply-accumulate operations per image (Conv2D + Dense)."""
    return int(layer_table(model).macs.sum())


ARCH_SPECS = {
    "A": dict(n_blocks=3, use_bn=False, dropout=0.0, l2=0.0, augment=False),
    "B": dict(n_blocks=4, use_bn=True, dropout=0.5, l2=1e-4, augment=True),
    "E3": dict(n_blocks=4, use_bn=False, dropout=0.5, l2=1e-4, augment=True),
    "E8": dict(n_blocks=3, use_bn=True, dropout=0.5, l2=1e-4, augment=True),
    "E9": dict(n_blocks=5, use_bn=True, dropout=0.5, l2=1e-4, augment=True),
}


def verify_architectures() -> pd.DataFrame:
    """Build A, B, E3, E8, E9 and assert parameter counts against the
    hand-calculated values in config (fails loudly on any mismatch)."""
    rows = []
    for name, spec in ARCH_SPECS.items():
        m = build_custom_cnn(**spec, name=name)
        total = m.count_params()
        non_tr = sum(int(np.prod(w.shape)) for w in m.non_trainable_weights)
        last = m.get_layer(f"block{spec['n_blocks']}_relu").output.shape
        rows.append(dict(model=name, params=total, expected=C.EXPECTED_PARAMS[name],
                         non_trainable=non_tr, expected_non_trainable=C.EXPECTED_NON_TRAINABLE[name],
                         last_conv_map=f"{last[1]}x{last[2]}x{last[3]}",
                         rf_last_conv_px=theoretical_rf(spec["n_blocks"]),
                         gmacs=count_macs(m) / 1e9))
    df = pd.DataFrame(rows)
    bad = df[(df.params != df.expected) | (df.non_trainable != df.expected_non_trainable)]
    if len(bad):
        raise AssertionError(f"Parameter counts differ from hand calculation:\n{bad}")
    return df
