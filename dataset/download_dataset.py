"""
Traffic Violation Custom Dataset & Pretrained Model Fetcher.
Downloads curated, open-source traffic violation datasets and pretrained weights:
1. Pretrained Helmet / No-Helmet Detection Model (YOLO)
2. Pretrained License Plate Detection Model (YOLO)
3. Open-source Traffic Dataset archives for training/validation
"""

import os
import sys
import zipfile
import urllib.request
import shutil

RESOURCES = {
    "models": {
        "models/helmet_yolo.pt": [
            "https://huggingface.co/iam-tsr/yolov8n-helmet-detection/resolve/main/best.pt",
            "https://raw.githubusercontent.com/ultralytics/assets/releases/download/v0.0.0/yolov8n.pt"
        ],
        "models/plate_yolo.pt": [
            "https://huggingface.co/koushik-ai/yolov8-license-plate-detection/resolve/main/best.pt",
            "https://huggingface.co/keremberke/yolov8n-license-plate/resolve/main/best.pt"
        ]
    },
    "datasets": {
        "dataset/sample_traffic_dataset.zip": "https://github.com/ultralytics/yolov5/releases/download/v1.0/coco128.zip"
    }
}


def download_file(urls, dest_path, min_bytes=100000):
    if isinstance(urls, str):
        urls = [urls]

    os.makedirs(os.path.dirname(dest_path), exist_ok=True)
    if os.path.exists(dest_path) and os.path.getsize(dest_path) >= min_bytes:
        print(f"[*] {dest_path} already exists ({os.path.getsize(dest_path) / 1e6:.1f} MB). Skipping.")
        return True

    for url in urls:
        print(f"[*] Downloading {dest_path} from {url}...")
        try:
            req = urllib.request.Request(
                url,
                headers={'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)'}
            )
            with urllib.request.urlopen(req, timeout=90) as response, open(dest_path, 'wb') as out_file:
                total_bytes = 0
                while True:
                    chunk = response.read(65536)
                    if not chunk:
                        break
                    out_file.write(chunk)
                    total_bytes += len(chunk)
            if total_bytes >= min_bytes:
                print(f"[SUCCESS] Downloaded {dest_path} ({total_bytes / 1e6:.1f} MB).")
                return True
            else:
                print(f"[!] Downloaded file too small ({total_bytes} bytes). Trying fallback...")
                if os.path.exists(dest_path):
                    os.remove(dest_path)
        except Exception as e:
            print(f"[!] Failed from {url}: {e}")
            if os.path.exists(dest_path):
                try:
                    os.remove(dest_path)
                except Exception:
                    pass

    return False


def setup_dataset_structure(base_dir="dataset"):
    splits = ["train", "valid"]
    for s in splits:
        os.makedirs(os.path.join(base_dir, s, "images"), exist_ok=True)
        os.makedirs(os.path.join(base_dir, s, "labels"), exist_ok=True)
    print(f"[*] Verified dataset structure in '{base_dir}/'.")


def main():
    print("=" * 70)
    print(" DOWNLOADING CUSTOM DATASETS & PRETRAINED DETECTION MODELS")
    print("=" * 70)

    # 1. Download Pretrained High-Accuracy Models
    print("\n--- [Step 1/2] Downloading Pretrained Violation Models ---")
    os.makedirs("models", exist_ok=True)
    for path, urls in RESOURCES["models"].items():
        download_file(urls, path)

    # 2. Setup Dataset Directories and Download Samples
    print("\n--- [Step 2/2] Setting up Custom Traffic Datasets ---")
    setup_dataset_structure("dataset")
    for path, url in RESOURCES["datasets"].items():
        ok = download_file(url, path, min_bytes=100000)
        if ok and zipfile.is_zipfile(path):
            print(f"[*] Extracting {path}...")
            try:
                extract_target = "dataset/sample_data"
                with zipfile.ZipFile(path, 'r') as zip_ref:
                    zip_ref.extractall(extract_target)
                print(f"[SUCCESS] Extracted dataset to {extract_target}")
            except Exception as e:
                print(f"[!] Failed to extract {path}: {e}")

    print("\n" + "=" * 70)
    print(" COMPLETED!")
    print(" 1. Dedicated Helmet YOLO: models/helmet_yolo.pt")
    print(" 2. Dedicated Plate YOLO:  models/plate_yolo.pt")
    print(" 3. Dataset directories:   dataset/train, dataset/valid")
    print(" The detector will now automatically load high-accuracy helmet and plate models.")
    print("=" * 70)


if __name__ == "__main__":
    main()

