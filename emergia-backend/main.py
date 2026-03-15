from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import tensorflow as tf
import numpy as np
from PIL import Image
import io
import logging

# Setup Logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("EmergiaBackend")

app = FastAPI(title="Emergia AI - Ultrasound Diagnosis API")

# Enable CORS for React Native
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Constants
MODEL_PATH = "model/model_v3_quantized.tflite"
IMG_SIZE = (224, 224)

# Mapping based on typical ultrasound AI classes: 0: hemothorax, 1: normal, 2: pneumothorax
# (Adjust based on your classes.txt if different)
# Mapping based on alphanumeric directory order: 0: hemothorax, 1: normal, 2: pneumothorax
CLASS_MAPPING = {
    0: {"name": "HEMOTHORAX", "status": "CRITICAL", "recommendation": "Urgent surgical consult advised for potential pleural fluid collection."},
    1: {"name": "NORMAL", "status": "SAFE", "recommendation": "No evidence of acute thoracic emergency detected."},
    2: {"name": "PNEUMOTHORAX", "status": "CRITICAL", "recommendation": "Immediate clinical intervention for possible lung collapse (Tension PTX risk)."}
}


# Global TFLite Interpreter
interpreter = None
input_details = None
output_details = None

@app.on_event("startup")
def load_model():
    global interpreter, input_details, output_details
    try:
        logger.info(f"Loading TFLite model from {MODEL_PATH}...")
        interpreter = tf.lite.Interpreter(model_path=MODEL_PATH)
        interpreter.allocate_tensors()
        input_details = interpreter.get_input_details()
        output_details = interpreter.get_output_details()
        logger.info("Model loaded successfully.")
    except Exception as e:
        logger.error(f"Failed to load model: {e}")
        # We don't raise here to allow app to start, but /predict will fail
        pass

def preprocess_image(image_bytes: bytes):
    """
    Standardizes image for MobileNetV3:
    1. Decode -> 2. Resize -> 3. Normalize (0-1) -> 4. Expand Dims
    """
    try:
        # 1. Decode & Convert to RGB
        img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        
        # 2. Resize to 224x224
        img = img.resize(IMG_SIZE)
        
        # 3. Convert to numpy array and Normalize to 0-1
        img_array = np.array(img).astype(np.float32) / 255.0
        
        # 4. Expand dimensions for batch (1, 224, 224, 3)
        img_array = np.expand_dims(img_array, axis=0)
        
        return img_array
    except Exception as e:
        logger.error(f"Preprocessing error: {e}")
        raise HTTPException(status_code=400, detail="Invalid image format")

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    if interpreter is None:
        load_model() # Try loading again if it failed on startup
        if interpreter is None:
            raise HTTPException(status_code=503, detail="Model not initialized")

    # Read image
    content = await file.read()
    
    # Preprocess
    input_tensor = preprocess_image(content)

    # Run Inference
    try:
        interpreter.set_tensor(input_details[0]['index'], input_tensor)
        interpreter.invoke()
        output_data = interpreter.get_tensor(output_details[0]['index'])[0]
        
        # Get result
        pred_idx = np.argmax(output_data)
        confidence = float(output_data[pred_idx])
        
        result = CLASS_MAPPING.get(pred_idx, {"name": "UNKNOWN", "status": "UNKNOWN"})
        
        logger.info(f"Diagnosis: {result['name']} | Confidence: {confidence:.4f}")

        return {
            "diagnosis": result["name"],
            "confidence": round(confidence, 4),
            "status": result["status"],
            "recommendation": result["recommendation"]
        }
        
    except Exception as e:
        logger.error(f"Inference error: {e}")
        raise HTTPException(status_code=500, detail="Prediction failed")

@app.get("/")
def read_root():
    return {"message": "Emergia AI Backend is running. Use POST /predict to analyze images."}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
