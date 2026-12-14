# Name : Ayesha Iftikhar      Reg no:1021
# Lab 09 - A. Activation Functions
# Dataset: built-in Iris dataset 

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

tf.keras.utils.set_random_seed(42)


X, y = load_iris(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)


scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)


def test_activation(activation):
    model = keras.Sequential([
        layers.Input(shape=(4,)),               
        layers.Dense(64, activation=activation), 
        layers.Dense(3, activation="softmax")    
    ])

    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    model.fit(X_train, y_train, epochs=50, verbose=0)
    return model.evaluate(X_test, y_test, verbose=0)[1]

activations = ["tanh", "sigmoid", "relu", "leaky_relu", "linear"]

print("=== Iris: accuracy for each hidden-layer activation ===")
for name in activations:
    tf.keras.utils.set_random_seed(42)
    accuracy = test_activation(name)
    print(f"{name:<12} -> {accuracy:.4f}")
