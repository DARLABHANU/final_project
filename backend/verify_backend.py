import requests
import sys

url = "http://localhost:8000/predict"
file_path = r"c:\Users\daarl\OneDrive\Desktop\final_project\data\test\pneumothorax\Pneu_Avi_Video_002_frame_17.jpg"

try:
    with open(file_path, 'rb') as f:
        files = {'file': f}
        response = requests.post(url, files=files)
        
    if response.status_code == 200:
        print("✅ Backend Verification SUCCESSFUL")
        print("Response Content:")
        print(response.json())
    else:
        print(f"❌ Backend Verification FAILED (Status: {response.status_code})")
        print(response.text)
except Exception as e:
    print(f"❌ Error during verification: {e}")
