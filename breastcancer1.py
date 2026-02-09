from flask import Flask, request, jsonify, render_template
import tensorflow as tf
from tensorflow.keras import layers, Model
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import pandas as pd
import numpy as np
import joblib
import os
from keras.utils import custom_object_scope

# ============================================================
# 1️⃣  Définition du modèle GRU-SVM
# ============================================================

class GRUSVM(Model):
    def __init__(self, units=64, dropout_rate=0.3, **kwargs):
        super(GRUSVM, self).__init__(**kwargs)
        self.units = units
        self.dropout_rate = dropout_rate
        self.gru = layers.GRU(self.units, dropout=self.dropout_rate)
        self.svm_layer = layers.Dense(1, activation="sigmoid")

    def call(self, x):
        x = self.gru(x)
        return self.svm_layer(x)

    def get_config(self):
        config = super(GRUSVM, self).get_config()
        config.update({
            "units": self.units,
            "dropout_rate": self.dropout_rate
        })
        return config

# ============================================================
# 2️⃣  Chargement et préparation des données
# ============================================================

print("⏳ Chargement du dataset...")
data = pd.read_csv("data.csv")

if 'id' in data.columns:
    data = data.drop('id', axis=1)
if 'Unnamed: 32' in data.columns:
    data = data.drop('Unnamed: 32', axis=1)

data["diagnosis"] = data["diagnosis"].map({"M": 1, "B": 0})

X = data.drop("diagnosis", axis=1)
y = data["diagnosis"]

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.3, random_state=42)
X_train_gru = X_train.reshape(-1, 1, X_train.shape[1])
X_test_gru = X_test.reshape(-1, 1, X_test.shape[1])

# ============================================================
# 3️⃣  Entraînement du modèle
# ============================================================

print("🧠 Entraînement du modèle GRU-SVM...")
model = GRUSVM(units=64, dropout_rate=0.3)
model.compile(optimizer=tf.keras.optimizers.Adam(0.001),
              loss="binary_crossentropy", metrics=["accuracy"])

model.fit(X_train_gru, y_train, epochs=10, batch_size=32, verbose=1)
loss, acc = model.evaluate(X_test_gru, y_test, verbose=0)
print(f"✅ Accuracy du modèle : {acc:.4f}")

model.save("gru_svm_model.keras")
joblib.dump(scaler, "scaler.pkl")
print("✅ Modèle et scaler sauvegardés !")

# ============================================================
# 4️⃣  Interface Web Flask
# ============================================================

app = Flask(__name__)

with custom_object_scope({'GRUSVM': GRUSVM}):
    model = tf.keras.models.load_model("gru_svm_model.keras", compile=False)
scaler = joblib.load("scaler.pkl")

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json()
        features = np.array(data["features"], dtype=float)
        expected = scaler.mean_.shape[0]

        if len(features) > expected:
            features = features[:expected]
        elif len(features) < expected:
            features = np.pad(features, (0, expected - len(features)), mode='constant')

        features = features.reshape(1, -1)
        scaled = scaler.transform(features)
        reshaped = scaled.reshape(-1, 1, scaled.shape[1])

        prediction = model.predict(reshaped)
        result = "Malin 🧬" if prediction > 0.5 else "Bénin 🌸"

        return jsonify({"prediction": result, "score": float(prediction)})

    except Exception as e:
        return jsonify({"error": str(e)})

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    print(f"🚀 Serveur disponible sur http://127.0.0.1:{port}")
    app.run(debug=True, port=port)
