"""
Oxford-IIIT Pets | ResNet50 | TFDS | GPU-safe (TF 2.10 compatible)

Fixes:
- No manual dataset path (TFDS)
- Skips corrupted JPEGs
- Prevents GPU OOM (low VRAM friendly)
- Mixed precision
- image_size=160, batch_size=8
- Saves model as .h5
"""

# =========================
# Imports & GPU safety
# =========================
import os
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
import tensorflow_datasets as tfds

from tensorflow.keras.applications import ResNet50
from tensorflow.keras.applications.resnet50 import preprocess_input
from tensorflow.keras.layers import Dense, Dropout, GlobalAveragePooling2D
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint

from sklearn.metrics import confusion_matrix, classification_report, ConfusionMatrixDisplay

# ---- GPU memory safety ----
gpus = tf.config.list_physical_devices("GPU")
for gpu in gpus:
    tf.config.experimental.set_memory_growth(gpu, True)

# Mixed precision (VRAM saver)
from tensorflow.keras import mixed_precision
mixed_precision.set_global_policy("mixed_float16")

# =========================
# Config
# =========================
SEED = 42
IMG_SIZE = (160, 160)      # ↓ VRAM friendly
BATCH_SIZE = 8             # ↓ VRAM friendly
EPOCHS_HEAD = 6
EPOCHS_FINE = 6

OUTPUT_DIR = "outputs"
MODEL_PATH = os.path.join(OUTPUT_DIR, "best_model.h5")

AUTOTUNE = tf.data.AUTOTUNE
tf.keras.utils.set_random_seed(SEED)
os.makedirs(OUTPUT_DIR, exist_ok=True)

# =========================
# Load Oxford-IIIT Pets via TFDS
# =========================
(ds_train_raw, ds_val_raw, ds_test_raw), ds_info = tfds.load(
    "oxford_iiit_pet",
    split=["train[:80%]", "train[80%:]", "test"],
    as_supervised=True,
    with_info=True
)

class_names = ds_info.features["label"].names
num_classes = ds_info.features["label"].num_classes
print("Number of classes:", num_classes)

# =========================
# Data augmentation (train only)
# =========================
augment = tf.keras.Sequential(
    [
        tf.keras.layers.RandomFlip("horizontal"),
        tf.keras.layers.RandomRotation(0.05),
        tf.keras.layers.RandomZoom(0.1),
    ],
    name="augmentation"
)

def preprocess(image, label, training=False):
    image = tf.cast(image, tf.float32)
    image = tf.image.resize(image, IMG_SIZE)

    if training:
        image = augment(image, training=True)

    image = preprocess_input(image)
    label = tf.one_hot(label, num_classes)
    return image, label

train_ds = (
    ds_train_raw
    .shuffle(1500, seed=SEED)
    .map(lambda x, y: preprocess(x, y, training=True), num_parallel_calls=AUTOTUNE)
    .apply(tf.data.experimental.ignore_errors())  # ← bozuk JPEG’ler atlanır
    .batch(BATCH_SIZE)
    .prefetch(AUTOTUNE)
)

val_ds = (
    ds_val_raw
    .map(lambda x, y: preprocess(x, y, training=False), num_parallel_calls=AUTOTUNE)
    .apply(tf.data.experimental.ignore_errors())
    .batch(BATCH_SIZE)
    .prefetch(AUTOTUNE)
)

test_ds = (
    ds_test_raw
    .map(lambda x, y: preprocess(x, y, training=False), num_parallel_calls=AUTOTUNE)
    .apply(tf.data.experimental.ignore_errors())
    .batch(BATCH_SIZE)
    .prefetch(AUTOTUNE)
)

# =========================
# Build ResNet50 model
# =========================
base_model = ResNet50(
    weights="imagenet",
    include_top=False,
    input_shape=(*IMG_SIZE, 3)
)
base_model.trainable = False

x = base_model.output
x = GlobalAveragePooling2D()(x)
x = Dense(256, activation="relu")(x)
x = Dropout(0.5)(x)

# Important: output dtype float32 for mixed precision stability
outputs = Dense(num_classes, activation="softmax", dtype="float32")(x)

model = Model(inputs=base_model.input, outputs=outputs)

model.compile(
    optimizer=Adam(learning_rate=1e-4),
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# =========================
# Callbacks
# =========================
callbacks = [
    EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True),
    ReduceLROnPlateau(monitor="val_loss", factor=0.2, patience=2, min_lr=1e-6),
    ModelCheckpoint(MODEL_PATH, monitor="val_loss", save_best_only=True)
]

# =========================
# Stage 1: Train head
# =========================
history_head = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS_HEAD,
    callbacks=callbacks,
    verbose=1
)

# =========================
# Stage 2: Fine-tuning
# =========================
base_model.trainable = True
for layer in base_model.layers:
    if isinstance(layer, tf.keras.layers.BatchNormalization):
        layer.trainable = False

model.compile(
    optimizer=Adam(learning_rate=1e-5),
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

history_fine = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS_FINE,
    callbacks=callbacks,
    verbose=1
)

# =========================
# Plot training curves
# =========================
def merge_histories(h1, h2):
    merged = {}
    for k in set(h1.history) | set(h2.history):
        merged[k] = h1.history.get(k, []) + h2.history.get(k, [])
    return merged

hist = merge_histories(history_head, history_fine)

plt.figure()
plt.plot(hist["loss"], label="train_loss")
plt.plot(hist["val_loss"], label="val_loss")
plt.legend()
plt.title("Loss")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "training_curves.png"), dpi=200)
plt.show()

plt.figure()
plt.plot(hist["accuracy"], label="train_acc")
plt.plot(hist["val_accuracy"], label="val_acc")
plt.legend()
plt.title("Accuracy")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "training_curves_acc.png"), dpi=200)
plt.show()

# =========================
# Evaluation
# =========================
model = tf.keras.models.load_model(MODEL_PATH)

y_true, y_pred = [], []

for images, labels in test_ds:
    preds = model.predict(images, verbose=0)
    y_pred.extend(np.argmax(preds, axis=1))
    y_true.extend(np.argmax(labels.numpy(), axis=1))

report = classification_report(y_true, y_pred, target_names=class_names, digits=4)
print("\nClassification Report:\n", report)

with open(os.path.join(OUTPUT_DIR, "classification_report.txt"), "w", encoding="utf-8") as f:
    f.write(report)

cm = confusion_matrix(y_true, y_pred)
disp = ConfusionMatrixDisplay(cm, display_labels=class_names)

fig, ax = plt.subplots(figsize=(14, 12))
disp.plot(ax=ax, cmap="Blues", values_format="d")
ax.set_xticklabels(class_names, rotation=45, ha="right", fontsize=8)
ax.set_yticklabels(class_names, fontsize=8)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "confusion_matrix.png"), dpi=200)
plt.show()

print("\nTraining completed successfully.")
print("Model saved as:", MODEL_PATH)
