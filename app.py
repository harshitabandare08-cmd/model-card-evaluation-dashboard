import os
import joblib
import numpy as np
from flask import Flask, render_template, request, jsonify
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from train import build_and_save_artifacts, ARTIFACT_PATH

app = Flask(__name__)


def load_or_build_bundle():
    if not os.path.exists(ARTIFACT_PATH):
        print("No evaluation bundle found. Training and generating Model Cards now...")
        return build_and_save_artifacts()
    return joblib.load(ARTIFACT_PATH)


bundle = load_or_build_bundle()


@app.route("/")
def index():
    return render_template("index.html", bundle=bundle)


@app.route("/api/model-cards", methods=["GET"])
def get_model_cards():
    return jsonify(bundle)


@app.route("/api/threshold", methods=["POST"])
def evaluate_threshold():
    """Dynamically recomputes confusion matrix and classification metrics for a custom decision threshold."""
    data = request.get_json(silent=True) or {}
    model_key = data.get("model_key", "gradient_boosting")
    threshold = float(data.get("threshold", 0.5))
    threshold = max(0.05, min(0.95, threshold))

    card = bundle["models"].get(model_key)
    if not card:
        return jsonify({"error": "Unknown model identifier."}), 400

    y_true = np.array(card["y_test"])
    y_prob = np.array(card["y_prob"])
    y_pred = (y_prob >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()

    return jsonify({
        "model_key": model_key,
        "threshold": round(threshold, 2),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    })


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
