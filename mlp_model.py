# ===============================
# MLP pour le cancer du sein
# ===============================
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.optimizers import Adam
import joblib

print("📊 Chargement des données...")
data = pd.read_csv("data.csv")

# Nettoyage
if 'id' in data.columns:
    data = data.drop('id', axis=1)
if 'Unnamed: 32' in data.columns:
    data = data.drop('Unnamed: 32', axis=1)

data['diagnosis'] = data['diagnosis'].map({'M': 1, 'B': 0})
X = data.drop('diagnosis', axis=1)
y = data['diagnosis']

# Normalisation
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Division
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.3, random_state=42)

# ===============================
# Architecture du MLP
# ===============================
model = Sequential([
    Dense(64, activation='relu', input_shape=(X_train.shape[1],)),
    Dropout(0.3),
    Dense(32, activation='relu'),
    Dropout(0.2),
    Dense(1, activation='sigmoid')
])

model.compile(optimizer=Adam(learning_rate=0.001), loss='binary_crossentropy', metrics=['accuracy'])

print("🧠 Entraînement du modèle MLP...")
history = model.fit(X_train, y_train, epochs=20, batch_size=16, validation_data=(X_test, y_test), verbose=1)

# Évaluation
loss, acc = model.evaluate(X_test, y_test, verbose=0)
print(f"✅ Modèle entraîné avec accuracy = {acc:.4f}")


# Sauvegarde du modèle et scaler
model.save("mlp_model.keras")
joblib.dump(scaler, "mlp_scaler.pkl")

print("💾 Modèle et scaler sauvegardés avec succès !")
