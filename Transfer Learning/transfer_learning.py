"""
Pneumonia Classification with Transfer Learning (ResNet50)
Dataset: https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf

from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import ResNet50
from tensorflow.keras.applications.resnet50 import preprocess_input
from tensorflow.keras.layers import Dense, Dropout, GlobalAveragePooling2D
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau

from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay,
    f1_score
)
from sklearn.utils.class_weight import compute_class_weight

# =========================
# Reproducibility
# =========================
SEED = 42
tf.keras.utils.set_random_seed(SEED)

# =========================
# Config
# =========================
DATA_DIR = "chest_xray"
IMG_SIZE = (224, 224)
BATCH_SIZE = 32
CLASS_MODE = "binary"
BEST_MODEL_PATH = "best_model_resnet50.h5"

# =========================
# Data Generators
# =========================
train_datagen = ImageDataGenerator(
    preprocessing_function=preprocess_input,
    horizontal_flip=True,
    rotation_range=10,
    brightness_range=(0.8, 1.2),
    validation_split=0.1
)

test_datagen = ImageDataGenerator(
    preprocessing_function=preprocess_input
)

train_gen = train_datagen.flow_from_directory(
    os.path.join(DATA_DIR, "train"),
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode=CLASS_MODE,
    subset="training",
    shuffle=True,
    seed=SEED
)

val_gen = train_datagen.flow_from_directory(
    os.path.join(DATA_DIR, "train"),
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode=CLASS_MODE,
    subset="validation",
    shuffle=False
)

test_gen = test_datagen.flow_from_directory(
    os.path.join(DATA_DIR, "test"),
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode=CLASS_MODE,
    shuffle=False
)

class_names = list(train_gen.class_indices.keys())
print("Class indices:", train_gen.class_indices)

# =========================
# Visualization (no preprocess)
# =========================
viz_datagen = ImageDataGenerator(rescale=1/255.0)
viz_gen = viz_datagen.flow_from_directory(
    os.path.join(DATA_DIR, "train"),
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode=CLASS_MODE,
    shuffle=True,
    seed=SEED
)

images, labels = next(viz_gen)
plt.figure(figsize=(10, 4))
for i in range(4):
    ax = plt.subplot(1, 4, i + 1)
    ax.imshow(images[i])
    ax.set_title(class_names[int(labels[i])])
    ax.axis("off")
plt.tight_layout()
plt.show()

# =========================
# class_weight (CRITICAL)
# =========================
y_train = train_gen.classes
classes = np.unique(y_train)
weights = compute_class_weight(
    class_weight="balanced",
    classes=classes,
    y=y_train
)
class_weight = {int(c): float(w) for c, w in zip(classes, weights)}
print("Class weights:", class_weight)

# =========================
# Model: ResNet50
# =========================
base_model = ResNet50(
    weights="imagenet",
    include_top=False,
    input_shape=(*IMG_SIZE, 3)
)

base_model.trainable = False

x = base_model.output
x = GlobalAveragePooling2D()(x)
x = Dense(128, activation="relu")(x)
x = Dropout(0.5)(x)
pred = Dense(1, activation="sigmoid")(x)

model = Model(inputs=base_model.input, outputs=pred)

model.compile(
    optimizer=Adam(learning_rate=1e-4),
    loss="binary_crossentropy",
    metrics=["accuracy", tf.keras.metrics.AUC(name="auc")]
)

callbacks = [
    EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True),
    ReduceLROnPlateau(monitor="val_loss", factor=0.2, patience=2, min_lr=1e-6),
    ModelCheckpoint(BEST_MODEL_PATH, monitor="val_loss", save_best_only=True)
]

model.summary()

# =========================
# Train
# =========================
model.fit(
    train_gen,
    validation_data=val_gen,
    epochs=10,
    callbacks=callbacks,
    class_weight=class_weight,
    verbose=1
)

# =========================
# Load best weights
# =========================
model.load_weights(BEST_MODEL_PATH)

# =========================
# Threshold tuning (VALIDATION)
# =========================
val_probs = model.predict(val_gen, verbose=0).ravel()
val_true = val_gen.classes

thresholds = np.linspace(0.1, 0.9, 81)
f1_scores = []

for t in thresholds:
    preds = (val_probs >= t).astype(int)
    f1_scores.append(f1_score(val_true, preds))

best_idx = int(np.argmax(f1_scores))
best_threshold = float(thresholds[best_idx])

print(f"\nBest threshold (val F1 max): {best_threshold:.3f}")
print(f"Best validation F1: {f1_scores[best_idx]:.4f}")

# =========================
# Test Evaluation (BEST threshold)
# =========================
test_probs = model.predict(test_gen, verbose=1).ravel()
test_true = test_gen.classes
test_pred = (test_probs >= best_threshold).astype(int)

cm = confusion_matrix(test_true, test_pred)
disp = ConfusionMatrixDisplay(cm, display_labels=class_names)

plt.figure(figsize=(8, 8))
disp.plot(cmap="Blues", colorbar=False, values_format="d")
plt.title(f"Test Confusion Matrix (thr={best_threshold:.2f})")
plt.show()

print("\nClassification Report:")
print(classification_report(test_true, test_pred, target_names=class_names, digits=3))
