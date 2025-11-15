# plot_history.py
import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

HISTORY = Path("models/history.json")
OUT_PLOT = Path("models/train_history.png")

if not HISTORY.exists():
    print("History file not found:", HISTORY)
    raise SystemExit(1)

with open(HISTORY, "r", encoding="utf-8") as f:
    h = json.load(f)

# typical keys: loss, val_loss, accuracy, val_accuracy
plt.figure(figsize=(10,4))
plt.subplot(1,2,1)
plt.plot(h.get("loss", []), label="train_loss")
plt.plot(h.get("val_loss", []), label="val_loss")
plt.legend(); plt.title("Loss")
plt.subplot(1,2,2)
plt.plot(h.get("accuracy", []), label="train_acc")
plt.plot(h.get("val_accuracy", []), label="val_acc")
plt.legend(); plt.title("Accuracy")
plt.tight_layout()
plt.savefig(OUT_PLOT)
print("Saved plot to", OUT_PLOT)
