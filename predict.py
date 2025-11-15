# predict_fixed.py
import tensorflow as tf
import numpy as np
import pandas as pd
import json
from PIL import Image
from pathlib import Path
import sys
from tensorflow.keras.applications.efficientnet import preprocess_input as efficientnet_preprocess

# prefer the final saved full model if present
MODEL_PATH = Path("models/food_model.keras")    # full model saved by model.save(...)
# fallback to best checkpoint (only if it's a full model)
BEST_MODEL_PATH = Path("models/best_model.keras")
CLASS_INDICES_PATH = Path("models/class_indices.json")
CALORIES_CSV = Path("dataset/text/calories_master.csv")
IMG_SIZE = (224, 224)

def load_resources():
    model_path = MODEL_PATH if MODEL_PATH.exists() else BEST_MODEL_PATH
    if not model_path.exists():
        raise FileNotFoundError(f"Model file not found. Checked: {MODEL_PATH} and {BEST_MODEL_PATH}")
    model = tf.keras.models.load_model(model_path)
    with open(CLASS_INDICES_PATH, "r", encoding="utf-8") as f:
        class_to_idx = json.load(f)
    # invert: idx -> label
    idx_to_class = {int(v): k for k, v in class_to_idx.items()}
    df = pd.read_csv(CALORIES_CSV) if CALORIES_CSV.exists() else None
    if df is not None:
        if "class" in df.columns:
            df = df.rename(columns={"class": "label"})
        df = df.set_index("label")
    return model, idx_to_class, df

def predict(img_path, topk=3):
    model, idx_to_class, cal_df = load_resources()

    pil_img = Image.open(img_path).convert("RGB")
    pil_img = pil_img.resize(IMG_SIZE, resample=Image.BILINEAR)
    arr = np.array(pil_img).astype("float32")  # 0..255
    arr = efficientnet_preprocess(arr)         # same preprocessing as training
    arr = np.expand_dims(arr, 0)               # (1, H, W, 3)

    preds = model.predict(arr, verbose=0)[0]
    order = preds.argsort()[::-1][:topk]
    out = []
    for idx in order:
        label = idx_to_class.get(int(idx), f"class_{idx}")
        prob = float(preds[idx])
        nutrition = None
        if cal_df is not None and label in cal_df.index:
            nutrition = cal_df.loc[label].to_dict()
        out.append((label, prob, nutrition))
    return out

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python predict_fixed.py path/to/image.jpg")
        sys.exit(1)
    image_path = sys.argv[1]
    results = predict(image_path, topk=3)
    print("\nTop predictions:")
    for i, (label, prob, nut) in enumerate(results, 1):
        print(f"{i}. {label} — {prob*100:.2f}%")
        if nut is not None:
            print(f"   calories: {nut.get('calories_kcal')} kcal | protein: {nut.get('protein_g')} g | fat: {nut.get('fat_g')} g | carbs: {nut.get('carbs_g')} g")
        else:
            print("   (no nutrition info)")
    print()
