import os
import numpy as np
import tensorflow as tf
import json
from flask import Flask, request, jsonify, render_template
from PIL import Image
import io

app = Flask(__name__)

# ── Load model ──────────────────────────────────────────────────────────────
MODEL_PATH = "butterfly_cnn.keras"
model = tf.keras.models.load_model(MODEL_PATH)
print(f"[INFO] Model loaded from {MODEL_PATH}")

# ── Load label mapping ───────────────────────────────────────────────────────
import pandas as pd
df = pd.read_csv("butterfly_data/Training_set.csv")
_, unique_labels = pd.factorize(df["label"])
INT_TO_LABEL = {i: label for i, label in enumerate(unique_labels)}
print(f"[INFO] {len(INT_TO_LABEL)} classes loaded")

# ── Preprocessing ────────────────────────────────────────────────────────────
def preprocess(image_bytes):
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    img = img.resize((128, 128))
    arr = np.array(img, dtype=np.float32) / 255.0
    return np.expand_dims(arr, axis=0)   # (1, 128, 128, 3)

# ── Routes ───────────────────────────────────────────────────────────────────
@app.route("/")
def index():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400

    file = request.files["file"]
    if file.filename == "":
        return jsonify({"error": "Empty filename"}), 400

    try:
        img_bytes = file.read()
        x = preprocess(img_bytes)
        logits = model.predict(x, verbose=0)
        probs  = tf.nn.softmax(logits[0]).numpy()

        top5_idx  = np.argsort(probs)[::-1][:5]
        top5 = [
            {
                "rank":       int(i + 1),
                "species":    INT_TO_LABEL[int(idx)],
                "confidence": float(round(probs[idx] * 100, 2))
            }
            for i, idx in enumerate(top5_idx)
        ]

        return jsonify({
            "prediction": INT_TO_LABEL[int(top5_idx[0])],
            "confidence": float(round(probs[top5_idx[0]] * 100, 2)),
            "top5":       top5
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)
