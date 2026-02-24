import numpy as np
import tensorflow as tf
import os
import sys

# Constants
TFLITE_MODEL_PATH = "model_v3_quantized.tflite"
IMG_SIZE = (224, 224)
CONFIDENCE_THRESHOLD = 0.85 # Threshold for rejecting unrelated images

def load_classes():
    classes_file = "classes.txt"
    if os.path.exists(classes_file):
        with open(classes_file, "r") as f:
            return [line.strip() for line in f.readlines()]
    return ['hemothorax', 'normal', 'pneumothorax'] # Fallback

CLASS_NAMES = load_classes()

def run_inference(image_path):
    if not os.path.exists(TFLITE_MODEL_PATH):
        print(f"Error: Model file {TFLITE_MODEL_PATH} not found.")
        return

    if not os.path.exists(image_path):
        print(f"Error: Image file {image_path} not found.")
        return

    # 1. Load TFLite Model
    interpreter = tf.lite.Interpreter(model_path=TFLITE_MODEL_PATH)
    interpreter.allocate_tensors()

    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()

    # 2. Preprocess Image
    img = tf.keras.utils.load_img(image_path, target_size=IMG_SIZE)
    img_array = tf.keras.utils.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0) # Create batch axis
    
    # Apply MobileNetV3 normalization
    img_array = tf.keras.applications.mobilenet_v3.preprocess_input(img_array)

    # 3. Run Inference
    interpreter.set_tensor(input_details[0]['index'], img_array)
    interpreter.invoke()
    output_data = interpreter.get_tensor(output_details[0]['index'])[0]

    # 4. Result Interpretation
    prediction_idx = np.argmax(output_data)
    confidence = output_data[prediction_idx]
    
    print("\n" + "="*40)
    print("🔬 ULTRASOUND AI DIAGNOSIS REPORT")
    print("="*40)
    print(f"Image File: {os.path.basename(image_path)}")

    # Check for Low Confidence/Unknown Input
    if confidence < CONFIDENCE_THRESHOLD:
        print(f"Diagnosis:  EXTERNAL ENTITY / UNKNOWN INPUT")
        print(f"Confidence: {confidence * 100:.2f}% (Below Threshold)")
        print("="*40)
        print("💡 NOTE: This image does not appear to be a relevant lung ultrasound scan.")
        print("Please ensure you are uploading high-quality medical ultrasound images.")
        return

    diagnosis = CLASS_NAMES[prediction_idx]
    print(f"Diagnosis:  {diagnosis.upper()}")
    print(f"Confidence: {confidence * 100:.2f}%")
    print("="*40)

    # Clinical Recommendation based on output
    if diagnosis == 'pneumothorax':
        print("🚨 CRITICAL: Possible Lung Collapse detected. Immediate clinical intervention advised.")
    elif diagnosis == 'hemothorax':
        print("⚠️ URGENT: Possible Internal Bleeding (Hemothorax) detected. Rapid assessment required.")
    else:
        print("✅ NORMAL: No life-threatening emergency detected in the lung ultrasound.")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        run_inference(sys.argv[1])
    else:
        print("Usage: python infer_tflite.py <path_to_image>")
        # Try to find a sample image from the test set if no arg provided
        sample_path = "data/test/pneumothorax"
        if os.path.exists(sample_path):
            files = [f for f in os.listdir(sample_path) if f.endswith('.jpg')]
            if files:
                print(f"Example: python infer_tflite.py data/test/pneumothorax/{files[0]}")
