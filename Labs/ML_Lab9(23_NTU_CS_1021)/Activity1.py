# Name : Ayesha Iftikhar      reg no: 1021

# Lab 09 - Activity 1: Compare Activation Functions



import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score


df = pd.read_csv("diabetes.csv")
if "Outcome" not in df.columns and "y" in df.columns:
    df = df.rename(columns={"y": "Outcome"})
print("Dataset shape:", df.shape)
print("\\nClass counts:")
print(df["Outcome"].value_counts())


missing_zero_columns = [
    "Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"
]
for column in missing_zero_columns:
    df[column] = df[column].replace(0, np.nan)
    df[column] = df[column].fillna(df[column].median())

X = df.drop(columns=["Outcome"]).values
y = df["Outcome"].values


X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)


activation_names = ["relu", "tanh", "sigmoid", "leaky_relu"]
seeds = [11, 22, 33]
average_accuracies = {}

def build_model(activation):
    model = keras.Sequential([
        layers.Input(shape=(X_train.shape[1],)),
        layers.Dense(16, activation=activation),
        layers.Dense(1, activation="sigmoid")
    ])
    model.compile(
        optimizer="adam",
        loss="binary_crossentropy",
        metrics=["accuracy"]
    )
    return model

for activation in activation_names:
    run_accuracies = []
    for seed in seeds:
        tf.keras.utils.set_random_seed(seed)
        model = build_model(activation)
        model.fit(X_train, y_train, epochs=50, verbose=0)
        probabilities = model.predict(X_test, verbose=0).ravel()
        predictions = (probabilities >= 0.5).astype(int)
        run_accuracies.append(accuracy_score(y_test, predictions))

    average_accuracies[activation] = float(np.mean(run_accuracies))
    print(
        f"{activation:<12} runs={np.round(run_accuracies, 4)} "
        f"average={average_accuracies[activation]:.4f}"
    )


plt.figure(figsize=(8, 5))
plt.bar(average_accuracies.keys(), average_accuracies.values())
plt.ylim(0, 1)
plt.xlabel("Activation Function")
plt.ylabel("Average Test Accuracy")
plt.title("Activity 1: Average Accuracy of Activation Functions")
plt.tight_layout()
plt.show()

best_activation = max(average_accuracies, key=average_accuracies.get)
print("\\nBest average activation:", best_activation)
print("Write-up:")
print(f"1. {best_activation} achieved the highest average test accuracy in these runs.")
print("2. Activation functions change how the network learns patterns.")
print("3. Results can vary with the train/test split, random seed and training settings.")
