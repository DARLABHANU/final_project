import requests
import os

url = "http://localhost:8000/predict"

test_samples = [
    {
        "category": "PNEUMOTHORAX",
        "path": r"c:\Users\daarl\OneDrive\Desktop\final_project\data\test\pneumothorax\Pneu_Avi_Video_002_frame_17.jpg"
    },
    {
        "category": "NORMAL",
        "path": r"c:\Users\daarl\OneDrive\Desktop\final_project\data\test\normal\Reg_Avi_Image002_frame_19.jpg"
    },
    {
        "category": "HEMOTHORAX",
        "path": r"c:\Users\daarl\OneDrive\Desktop\final_project\data\test\hemothorax\hemo_convex_volpecelli_sonographic_v5 (1)_frame_14.jpg"
    }
]

print(f"{'Actual Category':<15} | {'AI Diagnosis':<15} | {'Confidence':<10} | {'Status':<10}")
print("-" * 60)

for sample in test_samples:
    with open(sample['path'], 'rb') as f:
        files = {'file': f}
        response = requests.post(url, files=files)
        
    if response.status_code == 200:
        data = response.json()
        print(f"{sample['category']:<15} | {data['diagnosis']:<15} | {data['confidence']:<10} | {data['status']:<10}")
    else:
        print(f"Error for {sample['category']}: {response.status_code}")
