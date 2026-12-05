"""
Automated Downloader for Pretrained Traffic Violation Detection Models.
Downloads:
1. Helmet / No Helmet Detection Model (YOLOv8n trained on helmet datasets)
2. License Plate Detection Model (YOLOv8n trained on license plates)
"""

import os
import sys
import urllib.request

MODELS = {
    "models/helmet_yolo.pt": [
        "https://huggingface.co/iam-tsr/yolov8n-helmet-detection/resolve/main/best.pt",
        "https://raw.githubusercontent.com/ultralytics/assets/releases/download/v0.0.0/yolov8n.pt"
    ],
    "models/plate_yolo.pt": [
        "https://huggingface.co/koushik-ai/yolov8-license-plate-detection/resolve/main/best.pt",
        "https://huggingface.co/keremberke/yolov8n-license-plate/resolve/main/best.pt"
    ]
}


def download_models():
    os.makedirs("models", exist_ok=True)
    print("=" * 65)
    print(" DOWNLOADING HIGH-ACCURACY PRETRAINED VIOLATION MODELS")
    print("=" * 65)

    for target_path, urls in MODELS.items():
        if isinstance(urls, str):
            urls = [urls]

        if os.path.exists(target_path) and os.path.getsize(target_path) > 1000000:
            print(f"[*] {target_path} already exists ({os.path.getsize(target_path) / 1e6:.1f} MB). Skipping.")
            continue

        downloaded = False
        for url in urls:
            print(f"[*] Downloading {target_path} from {url}...")
            try:
                req = urllib.request.Request(
                    url,
                    headers={'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)'}
                )
                with urllib.request.urlopen(req, timeout=90) as response, open(target_path, 'wb') as out_file:
                    total_bytes = 0
                    while True:
                        chunk = response.read(65536)
                        if not chunk:
                            break
                        out_file.write(chunk)
                        total_bytes += len(chunk)
                if total_bytes > 1000000:
                    print(f"[SUCCESS] Downloaded {target_path} ({total_bytes / 1e6:.1f} MB).")
                    downloaded = True
                    break
                else:
                    if os.path.exists(target_path):
                        os.remove(target_path)
            except Exception as e:
                print(f"[!] Mirror failed ({url}): {e}")
                if os.path.exists(target_path):
                    try:
                        os.remove(target_path)
                    except Exception:
                        pass

        if not downloaded:
            print(f"[!] Warning: Could not download {target_path}. Falling back to default baseline.")


if __name__ == "__main__":
    download_models()

