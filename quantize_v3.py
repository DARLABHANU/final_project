import os
import tensorflow as tf
import numpy as np

# Constants
MODEL_DIR = "saved_model_v3"
TFLITE_MODEL_PATH = "model_v3_quantized.tflite"
REPRESENTATIVE_DATA_DIR = "data/val"
IMG_SIZE = (224, 224)

def representative_data_gen():
    """Generates representative data for integer quantization calibration."""
    dataset = tf.keras.preprocessing.image_dataset_from_directory(
        REPRESENTATIVE_DATA_DIR,
        image_size=IMG_SIZE,
        batch_size=1,
        shuffle=True
    )
    # Use 100 samples for calibration
    for i, (img, label) in enumerate(dataset.take(100)):
        # Normalize as expectations of the model (MobileNetV3Large preprocess_input)
        img = tf.keras.applications.mobilenet_v3.preprocess_input(img)
        yield [img]

def quantize_model():
    print(f"Loading model via Keras from {MODEL_DIR}...")
    try:
        # Load the model directly to avoid some 'from_saved_model' quirks
        model = tf.keras.models.load_model(MODEL_DIR)
        converter = tf.lite.TFLiteConverter.from_keras_model(model)
        
        # Enable Standard Quantization (Dynamic Range)
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        
        print("Converting to TFLite...")
        tflite_model = converter.convert()
        
        with open(TFLITE_MODEL_PATH, "wb") as f:
            f.write(tflite_model)
        
        size_mb = os.path.getsize(TFLITE_MODEL_PATH) / (1024 * 1024)
        print(f"Quantized Model Saved: {TFLITE_MODEL_PATH} ({size_mb:.2f} MB)")
        
    except Exception as e:
        print(f"QUANTIZATION ERROR: {str(e)}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    if os.path.exists(MODEL_DIR):
        quantize_model()
    else:
        print(f"Error: {MODEL_DIR} not found. Ensure training is complete.")
