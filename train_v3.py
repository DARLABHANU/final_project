import os
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns

# Constants
IMG_SIZE = (224, 224)
BATCH_SIZE = 32
TRAIN_DIR = "data/train"
VAL_DIR = "data/val"
TEST_DIR = "data/test"

def build_dataset(data_dir):
    return tf.keras.preprocessing.image_dataset_from_directory(
        data_dir,
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        label_mode='int'
    )

# Data Loading
train_ds = build_dataset(TRAIN_DIR)
val_ds = build_dataset(VAL_DIR)
test_ds = build_dataset(TEST_DIR)

class_names = train_ds.class_names
num_classes = len(class_names)
print(f"Classes found: {class_names} ({num_classes} classes)")

# Performance optimization
AUTOTUNE = tf.data.AUTOTUNE
train_ds = train_ds.cache().shuffle(1000).prefetch(buffer_size=AUTOTUNE)
val_ds = val_ds.cache().prefetch(buffer_size=AUTOTUNE)
test_ds = test_ds.cache().prefetch(buffer_size=AUTOTUNE)

# Medical-grade Augmentation
data_augmentation = keras.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.05), # Subtle rotation common in handheld scanning
    layers.RandomZoom(0.1),
    layers.RandomBrightness(0.1), # Lighting variability
    layers.RandomContrast(0.1),   # Ultrasound contrast variability
])

# Model Architecture (MobileNetV3Large for power-efficiency)
def create_model(num_classes):
    base_model = tf.keras.applications.MobileNetV3Large(
        input_shape=(224, 224, 3),
        include_top=False,
        weights="imagenet"
    )
    base_model.trainable = False # Initial training for top layers
    
    inputs = keras.Input(shape=(224, 224, 3))
    x = data_augmentation(inputs)
    x = tf.keras.applications.mobilenet_v3.preprocess_input(x)
    x = base_model(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.4)(x)
    x = layers.Dense(128, activation="relu")(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)
    
    return keras.Model(inputs, outputs), base_model

model, base_model = create_model(num_classes)

# Metrics formulation (Critical for medical: RECALL is key)
model.compile(
    optimizer=keras.optimizers.Adam(1e-3),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

# Training Phase 1: Top layers
print("Starting Phase 1 Training (Top Layers)...")
callbacks = [
    tf.keras.callbacks.EarlyStopping(patience=5, restore_best_weights=True),
    tf.keras.callbacks.ReduceLROnPlateau(factor=0.5, patience=3)
]

history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=20,
    callbacks=callbacks
)

# Training Phase 2: Fine-tuning
print("\nStarting Phase 2 Training (Fine-tuning)...")
base_model.trainable = True
# Unfreeze only the last few blocks of MobileNetV3
unfreeze_limit = 50
for layer in base_model.layers[:-unfreeze_limit]:
    layer.trainable = False

model.compile(
    optimizer=keras.optimizers.Adam(1e-5), # Very small learning rate
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

history_fine = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=10,
    callbacks=callbacks
)

# Model Export (Keras 3 format)
print("\nSaving model...")
model.save("model_v3.keras")

# Save class names for inference
with open("classes.txt", "w") as f:
    for name in class_names:
        f.write(f"{name}\n")
print(f"Class names saved to classes.txt: {class_names}")

# --- QUANTIZATION (Directly from model object) ---
print("\nStarting Quantization...")
converter = tf.lite.TFLiteConverter.from_keras_model(model)
converter.optimizations = [tf.lite.Optimize.DEFAULT]
tflite_model = converter.convert()

with open("model_v3_quantized.tflite", "wb") as f:
    f.write(tflite_model)
size_mb = os.path.getsize("model_v3_quantized.tflite") / (1024 * 1024)
print(f"Quantized TFLite Model Saved: model_v3_quantized.tflite ({size_mb:.2f} MB)")

# Evaluation on Test Set (Original Model)
print("\nEvaluation (Original Model) on Test Set:")
y_true = np.concatenate([y for x, y in test_ds], axis=0)
y_pred_probs = model.predict(test_ds)
y_pred = np.argmax(y_pred_probs, axis=1)

print("\nClassification Report:\n")
report = classification_report(y_true, y_pred, target_names=class_names)
print(report)

# Confusion Matrix
cm = confusion_matrix(y_true, y_pred)
plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt='d', xticklabels=class_names, yticklabels=class_names, cmap='Blues')
plt.title('Medical Diagnosis Confusion Matrix')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.savefig('results/confusion_matrix.png')
print("Confusion matrix saved to results/confusion_matrix.png")
