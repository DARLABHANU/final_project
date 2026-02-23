import os
import time
import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

# Constants
TFLITE_MODEL_PATH = "model_v3_quantized.tflite"
TEST_DIR = "data/test"
IMG_SIZE = (224, 224)

def load_test_data():
    dataset = tf.keras.preprocessing.image_dataset_from_directory(
        TEST_DIR,
        image_size=IMG_SIZE,
        batch_size=1,
        shuffle=False
    )
    class_names = dataset.class_names
    return dataset, class_names

def evaluate_tflite():
    if not os.path.exists(TFLITE_MODEL_PATH):
        print(f"Error: {TFLITE_MODEL_PATH} not found.")
        return

    print(f"Loading TFLite model: {TFLITE_MODEL_PATH}")
    interpreter = tf.lite.Interpreter(model_path=TFLITE_MODEL_PATH)
    interpreter.allocate_tensors()

    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()

    test_ds, class_names = load_test_data()
    
    y_true = []
    y_pred = []
    latencies = []

    print("Running inference on test set...")
    for img, label in test_ds:
        # Preprocess input (normalize)
        img_input = tf.keras.applications.mobilenet_v3.preprocess_input(img)
        
        # Set tensor
        interpreter.set_tensor(input_details[0]['index'], img_input)
        
        # Measure latency
        start_time = time.time()
        interpreter.invoke()
        end_time = time.time()
        latencies.append((end_time - start_time) * 1000) # ms
        
        # Get result
        output_data = interpreter.get_tensor(output_details[0]['index'])
        y_pred.append(np.argmax(output_data))
        y_true.append(label.numpy()[0])

    # Summary Metrics
    avg_latency = np.mean(latencies)
    accuracy = np.mean(np.array(y_true) == np.array(y_pred))
    
    print("\n" + "="*30)
    print("TFLITE PERFORMANCE REPORT")
    print("="*30)
    print(f"Average Inference Latency: {avg_latency:.2f} ms")
    print(f"Target Latency: <500 ms (Actual: {'PASS' if avg_latency < 500 else 'FAIL'})")
    print(f"Overall Accuracy: {accuracy*100:.2f}%")
    
    print("\nClassification Report:\n")
    print(classification_report(y_true, y_pred, target_names=class_names))
    
    # Save results
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', xticklabels=class_names, yticklabels=class_names, cmap='Greens')
    plt.title('TFLite Model Confusion Matrix')
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.savefig('results/tflite_confusion_matrix.png')
    print("Confusion matrix saved to results/tflite_confusion_matrix.png")

if __name__ == "__main__":
    evaluate_tflite()
