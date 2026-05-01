"""
Train EfficientNetB3 on the lung/colon image dataset.
Saves the model to backend/lung_model_ultrafast.h5
"""

import os
import pathlib
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.applications import EfficientNetB3
from tensorflow.keras.callbacks import (
    EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
)

# ── Paths ─────────────────────────────────────────────────────────────────────
SCRIPT_DIR   = pathlib.Path(__file__).parent
DATA_DIR     = SCRIPT_DIR / "data" / "lung_colon_image_set"
TRAIN_DIR    = DATA_DIR / "Train and Validation Set"
TEST_DIR     = DATA_DIR / "Test Set"
MODEL_PATH   = SCRIPT_DIR / "lung_model_ultrafast.h5"

# ── Hyper-parameters ──────────────────────────────────────────────────────────
IMG_SIZE       = 299          # EfficientNetB3 native resolution
BATCH_SIZE     = 32
EPOCHS_FROZEN  = 10           # train only the head with frozen base
EPOCHS_FINE    = 20           # fine-tune top layers of the base
VAL_SPLIT      = 0.2          # fraction of TRAIN_DIR used for validation
SEED           = 42
NUM_CLASSES    = 5
AUTOTUNE       = tf.data.AUTOTUNE

CLASS_NAMES = ["colon_aca", "colon_n", "lung_aca", "lung_n", "lung_scc"]


# ── Dataset helpers ───────────────────────────────────────────────────────────
def make_dataset(directory, validation_split=None, subset=None,
                 shuffle=True, augment=False):
    ds = keras.utils.image_dataset_from_directory(
        directory,
        labels="inferred",
        label_mode="categorical",
        class_names=CLASS_NAMES,
        image_size=(IMG_SIZE, IMG_SIZE),
        batch_size=BATCH_SIZE,
        shuffle=shuffle,
        seed=SEED,
        validation_split=validation_split,
        subset=subset,
    )

    # EfficientNet expects pixel values in [0, 255]; its preprocessing layer
    # handles normalisation internally.  No manual rescaling needed.
    if augment:
        augmentation = keras.Sequential([
            layers.RandomFlip("horizontal_and_vertical"),
            layers.RandomRotation(0.15),
            layers.RandomZoom(0.1),
            layers.RandomBrightness(0.1),
        ], name="augmentation")
        ds = ds.map(lambda x, y: (augmentation(x, training=True), y),
                    num_parallel_calls=AUTOTUNE)

    return ds.prefetch(AUTOTUNE)


# ── Build model ───────────────────────────────────────────────────────────────
def build_model(num_classes: int = NUM_CLASSES) -> keras.Model:
    base = EfficientNetB3(
        include_top=False,
        weights="imagenet",
        input_shape=(IMG_SIZE, IMG_SIZE, 3),
    )
    base.trainable = False   # freeze for the first training phase

    inputs  = keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3))
    x       = base(inputs, training=False)
    x       = layers.GlobalAveragePooling2D()(x)
    x       = layers.BatchNormalization()(x)
    x       = layers.Dropout(0.4)(x)
    x       = layers.Dense(256, activation="relu")(x)
    x       = layers.Dropout(0.3)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)

    return keras.Model(inputs, outputs, name="EfficientNetB3_LungColon")


# ── Training ──────────────────────────────────────────────────────────────────
def train():
    print("TensorFlow version:", tf.__version__)
    print(f"Train dir  : {TRAIN_DIR}")
    print(f"Test dir   : {TEST_DIR}")
    print(f"Model will be saved to: {MODEL_PATH}\n")

    # -- Datasets
    train_ds = make_dataset(TRAIN_DIR, validation_split=VAL_SPLIT,
                            subset="training",  augment=True)
    val_ds   = make_dataset(TRAIN_DIR, validation_split=VAL_SPLIT,
                            subset="validation", augment=False)
    test_ds  = make_dataset(TEST_DIR,  shuffle=False, augment=False)

    print(f"Batches — train: {len(train_ds)}, val: {len(val_ds)}, "
          f"test: {len(test_ds)}")

    # -- Model
    model = build_model()
    model.summary()

    # ── Phase 1: train head only ───────────────────────────────────────────
    model.compile(
        optimizer=keras.optimizers.Adam(1e-3),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )

    callbacks_phase1 = [
        EarlyStopping(patience=5, restore_best_weights=True,
                      monitor="val_accuracy"),
        ReduceLROnPlateau(factor=0.5, patience=3, min_lr=1e-6,
                         monitor="val_loss", verbose=1),
        ModelCheckpoint(str(MODEL_PATH), save_best_only=True,
                        monitor="val_accuracy", verbose=1),
    ]

    print("\n── Phase 1: training head (base frozen) ──")
    history1 = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS_FROZEN,
        callbacks=callbacks_phase1,
    )

    # ── Phase 2: fine-tune top 60 layers of the base ───────────────────────
    base_model = model.get_layer("efficientnetb3")
    base_model.trainable = True
    for layer in base_model.layers[:-60]:
        layer.trainable = False

    model.compile(
        optimizer=keras.optimizers.Adam(1e-5),   # much lower LR
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )

    callbacks_phase2 = [
        EarlyStopping(patience=7, restore_best_weights=True,
                      monitor="val_accuracy"),
        ReduceLROnPlateau(factor=0.3, patience=3, min_lr=1e-7,
                         monitor="val_loss", verbose=1),
        ModelCheckpoint(str(MODEL_PATH), save_best_only=True,
                        monitor="val_accuracy", verbose=1),
    ]

    print("\n── Phase 2: fine-tuning top layers ──")
    history2 = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS_FINE,
        callbacks=callbacks_phase2,
    )

    # ── Evaluation on test set ─────────────────────────────────────────────
    print("\n── Test set evaluation ──")
    test_loss, test_acc = model.evaluate(test_ds, verbose=1)
    print(f"\nTest accuracy : {test_acc * 100:.2f}%")
    print(f"Test loss     : {test_loss:.4f}")

    # ── Save final model ───────────────────────────────────────────────────
    model.save(str(MODEL_PATH))
    print(f"\nModel saved → {MODEL_PATH}")

    # ── Per-class metrics ──────────────────────────────────────────────────
    print("\n── Per-class accuracy ──")
    y_true, y_pred = [], []
    for images, labels in test_ds:
        preds = model.predict(images, verbose=0)
        y_true.extend(np.argmax(labels.numpy(), axis=1))
        y_pred.extend(np.argmax(preds, axis=1))

    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    for i, cls in enumerate(CLASS_NAMES):
        mask    = y_true == i
        if mask.sum() == 0:
            continue
        cls_acc = (y_pred[mask] == i).mean()
        print(f"  {cls:<15} accuracy: {cls_acc * 100:.2f}%  "
              f"({mask.sum()} samples)")


if __name__ == "__main__":
    train()
