# Emergia AI Backend

This is the FastAPI backend for the Emergia Lung Ultrasound Diagnosis system. It serves the quantized TFLite model for mobile integration.

## Setup Instructions

1.  **Navigate to this directory**:
    ```bash
    cd emergia-backend
    ```

2.  **Create a virtual environment (Recommended)**:
    ```bash
    python -m venv venv
    venv\Scripts\activate
    ```

3.  **Install dependencies**:
    ```bash
    pip install -r requirements.txt
    ```

4.  **Run the server**:
    ```bash
    uvicorn main:app --host 0.0.0.0 --port 8000
    ```

## API Endpoint

**POST `/predict`**
- **Payload**: Multipart Form Data with key `file` (the ultrasound image).
- **Static Response**:
  ```json
  {
    "diagnosis": "PNEUMOTHORAX",
    "confidence": 0.998,
    "status": "CRITICAL"
  }
  ```

## Mobile Integration (React Native)

To connect your mobile app, ensure your phone/emulator is on the same network as the server and use the server's local IP address instead of `localhost`.
