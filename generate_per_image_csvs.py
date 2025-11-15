#!/usr/bin/env python3
"""
generate_csvs_small.py

Scans dataset/images/train and dataset/images/test for the selected classes
and writes per-image CSVs to dataset/text/:
  - train.csv
  - test.csv
  - calories_master.csv

Assumes your images are in:
  dataset/images/train/<class_name>/*.jpg
  dataset/images/test/<class_name>/*.jpg

Run:
  python generate_csvs_small.py
"""
from pathlib import Path
import csv
import os

# ---- CONFIG: change only if needed ----
CLASSES = [
    "cup_cakes",
    "chicken_wings",
    "deviled_eggs",
    "donuts",
    "french_fries",
    "fried_rice",
    "hamburger",
    "ice_cream",
    "pizza",
    "samosa"
]

DATA_IMAGES_ROOT = Path("dataset") / "images"
TRAIN_DIR = DATA_IMAGES_ROOT / "train"
TEST_DIR  = DATA_IMAGES_ROOT / "test"
OUT_DIR = Path("dataset") / "text"
OUT_DIR.mkdir(parents=True, exist_ok=True)

TRAIN_CSV = OUT_DIR / "train.csv"
TEST_CSV  = OUT_DIR / "test.csv"
MASTER_CSV = OUT_DIR / "calories_master.csv"

IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".tiff")

# Nutrition lookup for these classes (per-serving approximations)
# Format: (calories_kcal, protein_g, fat_g, carbs_g, serving_size_g)
NUTRITION_MAP = {
    "cup_cakes":     (200, 3.0, 10.0, 28.0, 65),
    "chicken_wings": (420, 25.0, 30.0, 6.0, 200),
    "deviled_eggs":  (150, 8.0, 12.0, 1.0, 70),
    "donuts":        (240, 3.0, 12.0, 30.0, 60),
    "french_fries":  (312, 3.4, 15.0, 41.0, 117),
    "fried_rice":    (300, 6.0, 10.0, 44.0, 200),
    "hamburger":     (295, 17.0, 12.0, 29.0, 120),
    "ice_cream":     (207, 3.5, 11.0, 24.0, 100),
    "pizza":         (266, 11.0, 10.0, 33.0, 140),
    "samosa":        (262, 5.0, 15.0, 28.0, 100)
}

def collect_rows(folder: Path):
    rows = []
    if not folder.exists():
        print(f"[WARN] folder does not exist: {folder}")
        return rows
    for cls in CLASSES:
        class_dir = folder / cls
        if not class_dir.exists():
            print(f"[WARN] class folder missing (skipping): {class_dir}")
            continue
        for root, _, files in os.walk(class_dir):
            for fname in files:
                if fname.lower().endswith(IMG_EXTS):
                    fp = Path(root) / fname
                    nut = NUTRITION_MAP.get(cls, ("", "", "", "", ""))
                    calories_kcal, protein_g, fat_g, carbs_g, serving_size_g = nut
                    rows.append({
                        "filepath": str(fp.as_posix()),
                        "label": cls,
                        "calories_kcal": calories_kcal,
                        "protein_g": protein_g,
                        "fat_g": fat_g,
                        "carbs_g": carbs_g,
                        "serving_size_g": serving_size_g
                    })
    return rows

def write_csv(rows, outpath: Path):
    keys = ["filepath","label","calories_kcal","protein_g","fat_g","carbs_g","serving_size_g"]
    with outpath.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        for r in rows:
            writer.writerow(r)
    print(f"[OK] wrote {len(rows)} rows to {outpath}")

def write_master():
    keys = ["class","calories_kcal","protein_g","fat_g","carbs_g","serving_size_g"]
    with MASTER_CSV.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        for cls in CLASSES:
            nut = NUTRITION_MAP.get(cls, ("", "", "", "", ""))
            calories_kcal, protein_g, fat_g, carbs_g, serving_size_g = nut
            writer.writerow({
                "class": cls,
                "calories_kcal": calories_kcal,
                "protein_g": protein_g,
                "fat_g": fat_g,
                "carbs_g": carbs_g,
                "serving_size_g": serving_size_g
            })
    print(f"[OK] wrote master nutrition CSV to {MASTER_CSV}")

def main():
    print("Collecting train images...")
    train_rows = collect_rows(TRAIN_DIR)
    print("Collecting test images...")
    test_rows  = collect_rows(TEST_DIR)

    write_csv(train_rows, TRAIN_CSV)
    write_csv(test_rows, TEST_CSV)
    write_master()

    missing_train = sum(1 for r in train_rows if r["calories_kcal"] == "")
    missing_test  = sum(1 for r in test_rows if r["calories_kcal"] == "")
    print("\nSummary:")
    print(f"  train rows: {len(train_rows)} (missing nutrition: {missing_train})")
    print(f"  test  rows: {len(test_rows)} (missing nutrition: {missing_test})")
    print("  output folder:", OUT_DIR.resolve())

if __name__ == "__main__":
    main()
