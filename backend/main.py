import logging
import cv2
import numpy as np
import tensorflow as tf
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import uvicorn
import os

# 1. Setup Logging & App
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("MedicalAI")
app = FastAPI(title="Lung Ultrasound AI Diagnostic Service")

# 2. CORS Support (Essential for React Native/Mobile integration)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 3. Model Constants & Class Mapping
# Based on training directory order: 0: hemothorax, 1: normal, 2: pneumothorax
MODEL_PATH = "model_v3_quantized.tflite"
IMG_SIZE = (224, 224)
CLASS_NAMES = {0: "HEMOTHORAX", 1: "NORMAL", 2: "PNEUMOTHORAX"}
STATUS_MAP = {"NORMAL": "SAFE", "PNEUMOTHORAX": "CRITICAL", "HEMOTHORAX": "CRITICAL"}

# 4. Load Model once on startup
interpreter = None
input_details = None
output_details = None

def load_model():
    global interpreter, input_details, output_details
    logger.info(f"Checking for model at {os.path.abspath(MODEL_PATH)}...")
    if not os.path.exists(MODEL_PATH):
        logger.error("Model file not found!")
        return
    try:
        interpreter = tf.lite.Interpreter(model_path=MODEL_PATH)
        interpreter.allocate_tensors()
        input_details = interpreter.get_input_details()
        output_details = interpreter.get_output_details()
        logger.info("AI Model loaded successfully into TFLite Interpreter.")
    except Exception as e:
        logger.error(f"Critical Error: Could not load model: {e}")

@app.on_event("startup")
async def startup_event():
    load_model()

def preprocess_image(file_bytes):
    """Mirror of the training pipeline: Resize + Normalize (0-1)"""
    # Use OpenCV to decode the image from bytes
    nparr = np.frombuffer(file_bytes, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    
    if img is None:
        raise ValueError("Invalid image file")

    # Resize to 224x224
    img = cv2.resize(img, IMG_SIZE)
    # Convert BGR (OpenCV default) to RGB
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    # Normalize pixel values to [0, 1]
    img = img.astype(np.float32) / 255.0
    # Expand dimensions for batch size [1, 224, 224, 3]
    return np.expand_dims(img, axis=0)

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    global interpreter
    if interpreter is None:
        load_model()
        if interpreter is None:
            raise HTTPException(status_code=503, detail="AI Model not ready")

    try:
        # 1. Read uploaded file
        contents = await file.read()
        # 2. Preprocess exactly like training
        input_data = preprocess_image(contents)

        # 3. Run Inference
        interpreter.set_tensor(input_details[0]['index'], input_data)
        interpreter.invoke()
        
        # 4. Extract results
        output_data = interpreter.get_tensor(output_details[0]['index'])[0]
        prediction_idx = np.argmax(output_data)
        confidence = float(output_data[prediction_idx])
        
        diagnosis = CLASS_NAMES.get(prediction_idx, "UNKNOWN")
        status = STATUS_MAP.get(diagnosis, "UNKNOWN")

        logger.info(f"AI Result: {diagnosis} ({confidence:.2%})")

        return {
            "diagnosis": diagnosis,
            "confidence": round(confidence, 4),
            "status": status
        }

    except Exception as e:
        logger.error(f"Prediction Error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Error processing image: {str(e)}")

@app.get("/")
def read_root():
    return {"message": "Lung Ultrasound AI is online. Send POST to /predict"}

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
