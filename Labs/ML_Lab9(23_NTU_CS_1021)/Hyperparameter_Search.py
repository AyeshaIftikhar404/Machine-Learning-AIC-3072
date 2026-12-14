# Name : Ayesha Iftikhar       Reg no: 1021

# Lab 09 - B. Hyperparameter Search
# Dataset: built-in Wine dataset 
# Compares Grid Search, Random Search and Hyperband.

import time
import tensorflow as tf
import keras_tuner as kt
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split, GridSearchCV, RandomizedSearchCV
from sklearn.preprocessing import StandardScaler
from scikeras.wrappers import KerasClassifier


wine = load_wine()
X = wine.data
y = wine.target

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)


scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)


param_grid = {
    "model__optimizer": ["adam", "sgd"],
    "model__activation": ["relu", "tanh"],
    "model__neurons": [8, 32],
    "epochs": [10, 30]
}

def create_model(optimizer="adam", activation="relu", neurons=8):
    model = keras.Sequential([
        layers.Input(shape=(13,)),
        layers.Dense(neurons, activation=activation),
        layers.Dense(3, activation="softmax")
    ])
    model.compile(
        optimizer=optimizer,
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )
    return model

model = KerasClassifier(model=create_model, verbose=0, random_state=42)


print("\\n===== GRID SEARCH =====")
t0 = time.time()
grid = GridSearchCV(
    model, param_grid, cv=3, scoring="accuracy", n_jobs=1
)
grid.fit(X_train, y_train)
t_grid = time.time() - t0
grid_acc = grid.best_estimator_.score(X_test, y_test)

print("Combinations:", len(grid.cv_results_["params"]))
print("Best CV Accuracy:", round(grid.best_score_, 4))
print("Best Settings:", grid.best_params_)
print("Test Accuracy:", round(grid_acc, 4))
print("Time:", round(t_grid, 2), "seconds")

print("\\n===== RANDOM SEARCH =====")
t0 = time.time()
random_search = RandomizedSearchCV(
    model, param_grid, n_iter=5, cv=3,
    scoring="accuracy", random_state=42, n_jobs=1
)
random_search.fit(X_train, y_train)
t_random = time.time() - t0
random_acc = random_search.best_estimator_.score(X_test, y_test)

print("Combinations:", len(random_search.cv_results_["params"]))
print("Best CV Accuracy:", round(random_search.best_score_, 4))
print("Best Settings:", random_search.best_params_)
print("Test Accuracy:", round(random_acc, 4))
print("Time:", round(t_random, 2), "seconds")

print("\\n===== HYPERBAND =====")

def build_model(hp):
    net = keras.Sequential([
        layers.Input(shape=(13,)),
        layers.Dense(
            hp.Choice("neurons", [8, 32]),
            activation=hp.Choice("activation", ["relu", "tanh"])
        ),
        layers.Dense(3, activation="softmax")
    ])
    net.compile(
        optimizer=hp.Choice("optimizer", ["adam", "sgd"]),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )
    return net

t0 = time.time()
tuner = kt.Hyperband(
    build_model,
    objective="val_accuracy",
    max_epochs=30,
    directory="hb_dir",
    project_name="wine",
    overwrite=True
)

tuner.search(X_train, y_train, validation_split=0.2, verbose=0)


best_hp = tuner.get_best_hyperparameters(1)[0]
best_model = build_model(best_hp)
best_model.fit(X_train, y_train, epochs=30, verbose=0)
hb_acc = best_model.evaluate(X_test, y_test, verbose=0)[1]
t_hb = time.time() - t0

print("Best Settings:", best_hp.values)
print("Test Accuracy:", round(hb_acc, 4))
print("Time:", round(t_hb, 2), "seconds")


print("\\n===== FINAL COMPARISON =====")
print("Grid Search   :", round(grid_acc, 4), "| Time:", round(t_grid, 2))
print("Random Search :", round(random_acc, 4), "| Time:", round(t_random, 2))
print("Hyperband     :", round(hb_acc, 4), "| Time:", round(t_hb, 2))
