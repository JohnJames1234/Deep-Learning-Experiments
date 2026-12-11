import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.optimizers import Adam

# 1. Load and Preprocess the Breast Cancer Wisconsin Dataset
data = load_breast_cancer()
X = data.data
y = data.target  # 0 = Malignant, 1 = Benign

# Train-Test Split (80% Training, 20% Testing)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Feature Standardization
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Helper function to build and train different ANN configurations
def build_and_train(layers_config, dropout_rate, lr, batch_size, epochs, name):
    model = Sequential()
    for i, units in enumerate(layers_config):
        if i == 0:
            model.add(Dense(units, activation='relu', input_shape=(X_train.shape[1],)))
        else:
            model.add(Dense(units, activation='relu'))
        if dropout_rate > 0:
            model.add(Dropout(dropout_rate))

    # Binary Output Layer
    model.add(Dense(1, activation='sigmoid'))

    model.compile(
        optimizer=Adam(learning_rate=lr),
        loss='binary_crossentropy',
        metrics=['accuracy']
    )

    history = model.fit(
        X_train_scaled, y_train,
        epochs=epochs,
        batch_size=batch_size,
        validation_split=0.2,
        verbose=0
    )

    test_loss, test_acc = model.evaluate(X_test_scaled, y_test, verbose=0)
    print(f"{name:<32} | Train Acc: {history.history['accuracy'][-1]*100:.2f}% | "
          f"Val Acc: {history.history['val_accuracy'][-1]*100:.2f}% | Test Acc: {test_acc*100:.2f}%")
    return history

print("--- Training Different ANN Configurations ---")

# Configuration 1: Underfitting Model (Too small, high learning rate / few epochs)
hist_underfit = build_and_train(
    layers_config=[4], dropout_rate=0.0, lr=0.0005, batch_size=64, epochs=15,
    name="1. Underfit (1 layer, 4 units)"
)

# Configuration 2: Overfitting Model (Too deep/wide, no dropout, many epochs)
hist_overfit = build_and_train(
    layers_config=[256, 128, 64], dropout_rate=0.0, lr=0.005, batch_size=16, epochs=120,
    name="2. Overfit (3 layers, no dropout)"
)

# Configuration 3: Balanced Regularized Model (Optimal capacity + Dropout)
hist_balanced = build_and_train(
    layers_config=[32, 16], dropout_rate=0.3, lr=0.001, batch_size=32, epochs=60,
    name="3. Balanced (2 layers + Dropout)"
)

# 2. Plot Accuracy and Loss Curves to Identify Underfitting vs Overfitting
fig, axes = plt.subplots(2, 3, figsize=(16, 9))
configs = [
    (hist_underfit, "Underfitting Model (4 units, 15 epochs)"),
    (hist_overfit, "Overfitting Model (256-128-64, No Dropout)"),
    (hist_balanced, "Balanced Model (32-16, Dropout=0.3)")
]

for col, (hist, title) in enumerate(configs):
    # Accuracy Curves (Top Row)
    axes[0, col].plot(hist.history['accuracy'], label='Train Accuracy')
    axes[0, col].plot(hist.history['val_accuracy'], label='Val Accuracy', linestyle='--')
    axes[0, col].set_title(f"{title}\nAccuracy Curve")
    axes[0, col].set_xlabel("Epochs")
    axes[0, col].set_ylabel("Accuracy")
    axes[0, col].legend()
    axes[0, col].grid(True)

    # Loss Curves (Bottom Row)
    axes[1, col].plot(hist.history['loss'], label='Train Loss')
    axes[1, col].plot(hist.history['val_loss'], label='Val Loss', linestyle='--')
    axes[1, col].set_title("Loss Curve")
    axes[1, col].set_xlabel("Epochs")
    axes[1, col].set_ylabel("Binary Cross-Entropy Loss")
    axes[1, col].legend()
    axes[1, col].grid(True)

plt.tight_layout()
plt.show()
