# eval_confusion.py
import pandas as pd, numpy as np, json
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.metrics import classification_report, confusion_matrix
from pathlib import Path

MODEL = Path("models/best_model.keras")
TEST_CSV = Path("dataset/text/test.csv")
OUT_CM = Path("models/confusion_matrix.csv")

print("Loading model...")
model = load_model(MODEL)
print("Reading test CSV...")
test_df = pd.read_csv(TEST_CSV)
gen = ImageDataGenerator(rescale=1./255)
flow = gen.flow_from_dataframe(test_df, x_col="filepath", y_col="label",
                               target_size=(224,224), class_mode="categorical", batch_size=16, shuffle=False)
print("Predicting...")
preds = model.predict(flow, verbose=1)
y_pred = preds.argmax(axis=1)
y_true = flow.classes
labels = list(flow.class_indices.keys())
print("\nClassification report:\n")
print(classification_report(y_true, y_pred, target_names=labels, digits=4))
cm = confusion_matrix(y_true, y_pred)
np.savetxt(OUT_CM, cm, delimiter=",", fmt="%d")
print(f"\nSaved confusion matrix to {OUT_CM}")
