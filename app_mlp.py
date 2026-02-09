from flask import Flask, request, jsonify, render_template
import numpy as np
import tensorflow as tf
import joblib
import os

app = Flask(__name__)

# Chargement du modèle et du scaler
model = tf.keras.models.load_model("mlp_model.keras")
scaler = joblib.load("mlp_scaler.pkl")

@app.route("/")
def home():
    return render_template("index_mlp.html")

@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json()
        features = np.array(data["features"], dtype=float).reshape(1, -1)
        scaled = scaler.transform(features)
        prediction = model.predict(scaled)
        result = "Malin 🧬" if prediction > 0.5 else "Bénin 🌸"
        return jsonify({"prediction": result, "score": float(prediction)})
    except Exception as e:
        return jsonify({"error": str(e)})

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    print(f"🚀 Serveur MLP sur http://127.0.0.1:{port}")
    app.run(debug=True, port=port)
