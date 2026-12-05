"""
Colab Traffic Violation Dataset Fetcher & Merger.
Downloads the 3 Roboflow datasets used in the Colab training pipeline,
maps them into the unified 6-class YOLO dataset:
  0: helmet
  1: no_helmet
  2: seatbelt
  3: no_seatbelt
  4: mobile_phone
  5: triple_riding

Creates train/val/test splits (with a stratified ~10% test split from train),
validates YOLO annotations, and writes data.yaml.

Usage:
    set ROBOFLOW_API_KEY=your_key_here
    python dataset/prepare_colab_dataset.py --output dataset/Final_Traffic_Violation_Dataset
"""

import argparse
import glob
import os
import random
import shutil
from collections import Counter, defaultdict

import yaml

FINAL_CLASSES = [
    "helmet",
    "no_helmet",
    "seatbelt",
    "no_seatbelt",
    "mobile_phone",
    "triple_riding",
]
CLASS_TO_ID = {name: i for i, name in enumerate(FINAL_CLASSES)}

TRAFFIC_MAPPING = {
    "with helmet": "helmet",
    "without helmet": "no_helmet",
    "seatbelt": "seatbelt",
    "no seatbelt": "no_seatbelt",
    "using mobile phone": "mobile_phone",
}

TRIPLE_MAPPING = {
    "triple riding": "triple_riding",
    "more-than-2-person-on-2-wheeler": "triple_riding",
}

IMAGE_EXTS = ("*.jpg", "*.jpeg", "*.png", "*.JPG", "*.JPEG", "*.PNG")


def get_class_names(yaml_path):
    with open(yaml_path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    names = data["names"]
    if isinstance(names, dict):
        names = [names[i] for i in sorted(names.keys(), key=lambda x: int(x))]
    return names


def process_split(source_root, source_split, dest_root, dest_split, mapping, prefix):
    image_dir = os.path.join(source_root, source_split, "images")
    label_dir = os.path.join(source_root, source_split, "labels")
    if not os.path.isdir(image_dir) or not os.path.isdir(label_dir):
        print(f"[!] Missing split folder: {image_dir}")
        return 0

    dest_img_dir = os.path.join(dest_root, dest_split, "images")
    dest_lbl_dir = os.path.join(dest_root, dest_split, "labels")
    os.makedirs(dest_img_dir, exist_ok=True)
    os.makedirs(dest_lbl_dir, exist_ok=True)

    original_classes = get_class_names(os.path.join(source_root, "data.yaml"))
    image_files = []
    for ext in IMAGE_EXTS:
        image_files.extend(glob.glob(os.path.join(image_dir, ext)))

    copied = 0
    for image_path in image_files:
        base_name = os.path.splitext(os.path.basename(image_path))[0]
        label_path = os.path.join(label_dir, f"{base_name}.txt")
        if not os.path.exists(label_path):
            continue

        new_labels = []
        with open(label_path, "r", encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) != 5:
                    continue
                old_id = int(parts[0])
                if old_id >= len(original_classes):
                    continue
                old_name = str(original_classes[old_id]).lower().strip()
                new_name = mapping.get(old_name)
                if new_name is None:
                    continue
                new_labels.append(f"{CLASS_TO_ID[new_name]} {' '.join(parts[1:])}")

        if not new_labels:
            continue

        ext = os.path.splitext(image_path)[1]
        out_name = f"{prefix}_{base_name}"
        shutil.copy2(image_path, os.path.join(dest_img_dir, out_name + ext))
        with open(os.path.join(dest_lbl_dir, out_name + ".txt"), "w", encoding="utf-8") as f:
            f.write("\n".join(new_labels) + "\n")
        copied += 1

    print(f"[*] {prefix} ({source_split} -> {dest_split}): {copied} images copied")
    return copied


def create_stratified_test_split(dataset_root, ratio=0.10, seed=42):
    random.seed(seed)
    train_img_dir = os.path.join(dataset_root, "train", "images")
    train_lbl_dir = os.path.join(dataset_root, "train", "labels")
    test_img_dir = os.path.join(dataset_root, "test", "images")
    test_lbl_dir = os.path.join(dataset_root, "test", "labels")
    os.makedirs(test_img_dir, exist_ok=True)
    os.makedirs(test_lbl_dir, exist_ok=True)

    train_images = []
    for ext in IMAGE_EXTS:
        train_images.extend(glob.glob(os.path.join(train_img_dir, ext)))

    class_images = defaultdict(list)
    for img_path in train_images:
        base = os.path.splitext(os.path.basename(img_path))[0]
        lbl_path = os.path.join(train_lbl_dir, f"{base}.txt")
        if not os.path.exists(lbl_path):
            continue
        seen = set()
        with open(lbl_path, "r", encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) == 5:
                    seen.add(int(parts[0]))
        for cid in seen:
            class_images[cid].append(img_path)

    selected = set()
    for cid, imgs in class_images.items():
        random.shuffle(imgs)
        n_test = max(5, int(len(imgs) * ratio))
        selected.update(imgs[:n_test])

    moved = 0
    for img_path in selected:
        fname = os.path.basename(img_path)
        base = os.path.splitext(fname)[0]
        lbl_path = os.path.join(train_lbl_dir, f"{base}.txt")
        shutil.move(img_path, os.path.join(test_img_dir, fname))
        if os.path.exists(lbl_path):
            shutil.move(lbl_path, os.path.join(test_lbl_dir, f"{base}.txt"))
        moved += 1

    print(f"[*] Moved {moved} stratified images from train -> test.")


def print_distribution(dataset_root):
    for split in ("train", "val", "test"):
        lbl_dir = os.path.join(dataset_root, split, "labels")
        counts = Counter()
        for lbl_file in glob.glob(os.path.join(lbl_dir, "*.txt")):
            with open(lbl_file, "r", encoding="utf-8") as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) == 5:
                        cid = int(parts[0])
                        if 0 <= cid < len(FINAL_CLASSES):
                            counts[FINAL_CLASSES[cid]] += 1
        print(f"\n[{split.upper()}]")
        for cls_name in FINAL_CLASSES:
            print(f"  {cls_name:16s}: {counts[cls_name]}")


def main():
    parser = argparse.ArgumentParser(description="Prepare Colab 6-class Traffic Violation Dataset")
    parser.add_argument("--api-key", default=os.environ.get("ROBOFLOW_API_KEY"), help="Roboflow API key (or set ROBOFLOW_API_KEY)")
    parser.add_argument("--output", default="dataset/Final_Traffic_Violation_Dataset", help="Output dataset directory")
    parser.add_argument("--download-dir", default="dataset/raw_roboflow", help="Temporary folder for raw Roboflow downloads")
    parser.add_argument("--test-ratio", type=float, default=0.10, help="Fraction of train images moved to test")
    args = parser.parse_args()

    if not args.api_key:
        raise SystemExit("[ERROR] Provide --api-key or set ROBOFLOW_API_KEY environment variable.")

    from roboflow import Roboflow

    os.makedirs(args.download_dir, exist_ok=True)
    rf = Roboflow(api_key=args.api_key)

    cwd = os.getcwd()
    try:
        os.chdir(args.download_dir)
        traffic_train = rf.workspace("fyp-6uenr").project("trafficviolationtrain").version(1).download("yolov11")
        traffic_valid = rf.workspace("fyp-6uenr").project("trafficviolationvalid").version(1).download("yolov11")
        triple_ds = rf.workspace("triple-ride-rsysj").project("triple-riding-detection-pniom").version(1).download("yolov11")
    finally:
        os.chdir(cwd)

    dest_root = os.path.abspath(args.output)
    if os.path.exists(dest_root):
        shutil.rmtree(dest_root)

    process_split(traffic_train.location, "train", dest_root, "train", TRAFFIC_MAPPING, "traffic_train")
    process_split(traffic_valid.location, "valid", dest_root, "val", TRAFFIC_MAPPING, "traffic_valid")
    process_split(triple_ds.location, "train", dest_root, "train", TRIPLE_MAPPING, "triple_train")
    process_split(triple_ds.location, "valid", dest_root, "val", TRIPLE_MAPPING, "triple_valid")
    process_split(triple_ds.location, "test", dest_root, "test", TRIPLE_MAPPING, "triple_test")

    create_stratified_test_split(dest_root, ratio=args.test_ratio)

    data_yaml = {
        "path": dest_root,
        "train": "train/images",
        "val": "val/images",
        "test": "test/images",
        "names": FINAL_CLASSES,
        "nc": len(FINAL_CLASSES),
    }
    yaml_path = os.path.join(dest_root, "data.yaml")
    with open(yaml_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(data_yaml, f, sort_keys=False)

    print(f"\n[SUCCESS] Dataset ready at: {dest_root}")
    print(f"[SUCCESS] Config written to: {yaml_path}")
    print_distribution(dest_root)


if __name__ == "__main__":
    main()
