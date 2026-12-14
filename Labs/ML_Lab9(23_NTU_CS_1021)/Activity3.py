# Name :Ayesha Iftikhar        Reg no: 1021

# Lab 09 - Activity 3: Hyperband and Full Evaluation

import numpy as np
import pandas as pd
import tensorflow as tf
import keras_tuner as kt
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, ConfusionMatrixDisplay
)
import matplotlib.pyplot as plt


df = pd.read_csv("heart.csv")
print("Original dataset shape:", df.shape)
print("Duplicate rows:", df.duplicated().sum())

df = df.drop_duplicates().reset_index(drop=True)
print("Shape after removing duplicates:", df.shape)


possible_targets = ["target", "HeartDisease", "heart_disease", "output", "Outcome"]
target_column = next((c for c in possible_targets if c in df.columns), None)
if target_column is None:
    raise ValueError(
        "Target column not found. Expected one of: "
        + ", ".join(possible_targets)
        + ". Check the column names in heart.csv."
    )

X = df.drop(columns=[target_column])
y = df[target_column].values


X = pd.get_dummies(X, drop_first=False)
X = X.astype(float)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)


def build_model(hp):
    model = keras.Sequential([
        layers.Input(shape=(X_train_scaled.shape[1],)),
        layers.Dense(
            units=hp.Int("neurons", min_value=8, max_value=64, step=8),
            activation=hp.Choice("activation", ["relu", "tanh"])
        ),
        layers.Dense(1, activation="sigmoid")
    ])
    model.compile(
        optimizer=hp.Choice("optimizer", ["adam", "sgd"]),
        loss="binary_crossentropy",
        metrics=["accuracy"]
    )
    return model

tuner = kt.Hyperband(
    build_model,
    objective="val_accuracy",
    max_epochs=10,
    factor=3,
    directory="heart_hyperband",
    project_name="heart_disease",
    overwrite=True
)

print("\\n===== HYPERBAND SEARCH =====")
tuner.search(
    X_train_scaled, y_train,
    validation_split=0.2,
    callbacks=[keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=5, restore_best_weights=True
    )],
    verbose=1
)

best_hp = tuner.get_best_hyperparameters(1)[0]
print("Best Hyperparameters:", best_hp.values)

tf.keras.utils.set_random_seed(42)
best_model = build_model(best_hp)
best_model.fit(
    X_train_scaled, y_train,
    epochs=30,
    validation_split=0.2,
    callbacks=[keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=5, restore_best_weights=True
    )],
    verbose=0
)


probabilities = best_model.predict(X_test_scaled, verbose=0).ravel()
predictions = (probabilities >= 0.5).astype(int)

print("\\n===== NEURAL NETWORK EVALUATION =====")
print("Accuracy :", round(accuracy_score(y_test, predictions), 4))
print("Precision:", round(precision_score(y_test, predictions, zero_division=0), 4))
print("Recall   :", round(recall_score(y_test, predictions, zero_division=0), 4))
print("F1-score :", round(f1_score(y_test, predictions, zero_division=0), 4))
print("ROC-AUC  :", round(roc_auc_score(y_test, probabilities), 4))

nn_cm = confusion_matrix(y_test, predictions)
print("Confusion Matrix:")
print(nn_cm)
ConfusionMatrixDisplay(confusion_matrix=nn_cm).plot()
plt.title("Activity 3: Neural Network Confusion Matrix")
plt.tight_layout()
plt.show()


rf_model = RandomForestClassifier(
    n_estimators=100, random_state=42, class_weight="balanced"
)
rf_model.fit(X_train, y_train)
rf_predictions = rf_model.predict(X_test)
rf_probabilities = rf_model.predict_proba(X_test)[:, 1]

print("\\n===== RANDOM FOREST EVALUATION =====")
print("Accuracy :", round(accuracy_score(y_test, rf_predictions), 4))
print("Precision:", round(precision_score(y_test, rf_predictions, zero_division=0), 4))
print("Recall   :", round(recall_score(y_test, rf_predictions, zero_division=0), 4))
print("F1-score :", round(f1_score(y_test, rf_predictions, zero_division=0), 4))
print("ROC-AUC  :", round(roc_auc_score(y_test, rf_probabilities), 4))

rf_cm = confusion_matrix(y_test, rf_predictions)
print("Confusion Matrix:")
print(rf_cm)
ConfusionMatrixDisplay(confusion_matrix=rf_cm).plot()
plt.title("Activity 3: Random Forest Confusion Matrix")
plt.tight_layout()
plt.show()

results = pd.DataFrame({
    "Metric": ["Accuracy", "Precision", "Recall", "F1-score", "ROC-AUC"],
    "Neural Network": [
        accuracy_score(y_test, predictions),
        precision_score(y_test, predictions, zero_division=0),
        recall_score(y_test, predictions, zero_division=0),
        f1_score(y_test, predictions, zero_division=0),
        roc_auc_score(y_test, probabilities)
    ],
    "Random Forest": [
        accuracy_score(y_test, rf_predictions),
        precision_score(y_test, rf_predictions, zero_division=0),
        recall_score(y_test, rf_predictions, zero_division=0),
        f1_score(y_test, rf_predictions, zero_division=0),
        roc_auc_score(y_test, rf_probabilities)
    ]
})
print("\\n===== FINAL MODEL COMPARISON =====")
print(results.to_string(index=False))

print("\\nInterpretation:")
print("Compare recall carefully: a false negative means a patient with heart disease")
print("was predicted as not having it. In medical screening, this error can be serious.")
