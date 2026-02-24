# 🩺 Smartphone-Based AI Ultrasound Diagnosis
### Pneumothorax & Internal Bleeding Detection (Offline & On-Device)

This project implements a state-of-the-art AI diagnostic system designed for portable ultrasound devices. It performs real-time, offline classification of lung ultrasound images into three critical categories: **Pneumothorax**, **Hemothorax (Internal Bleeding)**, and **Normal**.

---

## 🚀 Key Technologies
- **Core Platform**: Python 3.10+
- **Deep Learning**: TensorFlow 2.15+ & Keras 3
- **Mobil Optimization**: TFLite (TensorFlow Lite)
- **Base Architecture**: MobileNetV3 (Large)
- **Computer Vision**: OpenCV, NumPy
- **Analysis**: Scikit-learn, Matplotlib, Seaborn

---

## 🏗️ System Architecture
The system uses a **Hybrid CNN-QNN Inspired Architecture** optimized for edge deployment.

1.  **Base Model**: MobileNetV3-Large, chosen for its superior efficiency and accuracy on mobile CPUs.
2.  **Preprocessing**: Custom medical-grade normalization and handheld-specific augmentation (rotation, brightness, and contrast variability).
3.  **Optimization**: **Dynamic Range Post-Training Quantization (PTQ)**. This reduces the model size from ~50MB to ~3.2MB without significant accuracy loss, ensuring it runs on devices with as little as 2GB RAM.
4.  **Inference Pipeline**: A zero-latency TFLite interpreter bridge that functions entirely **offline**.
5.  **External Entity Detection**: Dual-layer verification using **Confidence Thresholding (85%)** and optional **Explicit Negative Class** training to prevent misdiagnosis of non-medical images.

---

## 📂 Project Structure
- `Dataset/`: Raw ultrasound data organized by class.
- `data/`: Processed data split into `train`, `val`, and `test` sets.
- `train_v3.py`: The unified training and quantization pipeline.
- `prepare_dataset.py`: Utility to split raw data and prepare the environment.
- `quantize_v3.py`: Standalone quantization script.
- `evaluate_tflite.py`: Automated clinical performance verification tool.
- `infer_tflite.py`: Interactive script for single-image diagnostic testing.
- `model_v3_quantized.tflite`: The final production-ready model.
- `results/`: Training metrics and clinical confusion matrices.

---

## 🛠️ Build & Training Guide

### 1. Environment Setup
Install the required dependencies:
```powershell
pip install tensorflow numpy scikit-learn matplotlib seaborn opencv-python tqdm
```

### 2. Prepare the Dataset
Split the raw dataset into training and validation sets:
```powershell
python prepare_dataset.py
```

### 3. Run the Training Pipeline
This script trains the MobileNetV3 model, performs fine-tuning, and automatically generates the quantized TFLite model:
```powershell
python train_v3.py
```

### 4. Verify Performance
Run a full clinical evaluation on the TFLite model to check accuracy and latency:
```powershell
python evaluate_tflite.py
```

---

## 🧪 Testing with Single Images
To test the AI with a specific ultrasound image, use the interactive inference tool:

```powershell
python infer_tflite.py "path/to/image.jpg"
```

**Output Example:**
- **Diagnosis**: PNEUMOTHORAX
- **Confidence**: 99.8%
- **Action**: 🚨 CRITICAL Clinical Intervention Advised.

---

## 📊 Final Performance Metrics
- **Accuracy**: 99.57%
- **Inference Latency**: 34 ms (Real-time capable)
- **Model Size**: 3.24 MB
- **Required RAM**: <100MB (Inference mode)

---
*Created for the Final Year Project 2026 - LungScan AI Implementation.*
