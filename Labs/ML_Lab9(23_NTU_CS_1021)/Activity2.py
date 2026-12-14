# Name : Ayesha Iftikhar       Reg no :1021

# Lab 09 - Activity 2: Grid Search vs Random Search

import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from scikeras.wrappers import KerasClassifier
from sklearn.model_selection import train_test_split, GridSearchCV, RandomizedSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix, ConfusionMatrixDisplay
from sklearn.base import clone

df = pd.read_csv("train.csv")
print("Dataset shape:", df.shape)

target_column = "price_range"
if target_column not in df.columns:
    raise ValueError("train.csv must contain a 'price_range' target column.")


X = df.drop(columns=[target_column, "id"], errors="ignore")
y = df[target_column].values

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

param_grid = {
    "model__optimizer": ["adam", "sgd"],
    "model__activation": ["relu", "tanh"],
    "model__neurons": [16, 64],
    "epochs": [10, 30]
}

def create_model(optimizer="adam", activation="relu", neurons=16):
    model = keras.Sequential([
        layers.Input(shape=(X_train.shape[1],)),
        layers.Dense(neurons, activation=activation),
        layers.Dense(4, activation="softmax")
    ])
    model.compile(
        optimizer=optimizer,
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )
    return model

classifier = KerasClassifier(
    model=create_model, verbose=0, random_state=42
)


print("\\n===== GRID SEARCH =====")
start = time.time()
grid_search = GridSearchCV(
    classifier, param_grid, cv=3, scoring="accuracy", n_jobs=1
)
grid_search.fit(X_train, y_train)
grid_time = time.time() - start
grid_predictions = grid_search.best_estimator_.predict(X_test)
grid_accuracy = accuracy_score(y_test, grid_predictions)

print("Combinations:", len(grid_search.cv_results_["params"]))
print("Best settings:", grid_search.best_params_)
print("Best CV accuracy:", round(grid_search.best_score_, 4))
print("Test accuracy:", round(grid_accuracy, 4))
print("Time:", round(grid_time, 2), "seconds")


print("\\n===== RANDOM SEARCH =====")
start = time.time()
random_search = RandomizedSearchCV(
    classifier, param_grid, n_iter=5, cv=3,
    scoring="accuracy", random_state=42, n_jobs=1
)
random_search.fit(X_train, y_train)
random_time = time.time() - start
random_predictions = random_search.best_estimator_.predict(X_test)
random_accuracy = accuracy_score(y_test, random_predictions)

print("Combinations:", len(random_search.cv_results_["params"]))
print("Best settings:", random_search.best_params_)
print("Best CV accuracy:", round(random_search.best_score_, 4))
print("Test accuracy:", round(random_accuracy, 4))
print("Time:", round(random_time, 2), "seconds")


comparison = pd.DataFrame([
    {
        "Method": "Grid Search",
        "Best CV Accuracy": grid_search.best_score_,
        "Test Accuracy": grid_accuracy,
        "Time (seconds)": grid_time,
        "Best Settings": str(grid_search.best_params_)
    },
    {
        "Method": "Random Search",
        "Best CV Accuracy": random_search.best_score_,
        "Test Accuracy": random_accuracy,
        "Time (seconds)": random_time,
        "Best Settings": str(random_search.best_params_)
    }
])
print("\\n===== BEST SETTINGS COMPARISON =====")
print(comparison.to_string(index=False))

print("\\nDid Random Search find the same settings?",
      grid_search.best_params_ == random_search.best_params_)


best_model = clone(classifier)
best_model.set_params(**grid_search.best_params_)
best_model.fit(X_train, y_train)
final_predictions = best_model.predict(X_test)

cm = confusion_matrix(y_test, final_predictions)
print("\\nConfusion Matrix (retrained Grid Search best model):")
print(cm)

ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=sorted(np.unique(y))
).plot()
plt.title("Activity 2: Confusion Matrix")
plt.tight_layout()
plt.show()
