import numpy as np
import tensorflow as tf
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.metrics import classification_report, confusion_matrix
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense

# 1. Load the Iris Dataset
iris = load_iris()
X = iris.data                      # 4 morphological features
y = iris.target.reshape(-1, 1)     # Integer labels: 0 (Setosa), 1 (Versicolor), 2 (Virginica)
target_names = iris.target_names

# 2. One-Hot Encode the Target Labels
encoder = OneHotEncoder(sparse_output=False)
y_encoded = encoder.fit_transform(y)  # Converts 0 -> [1,0,0], 1 -> [0,1,0], 2 -> [0,0,1]

# 3. Train-Test Split (80% Training, 20% Testing)
X_train, X_test, y_train, y_test = train_test_split(
    X, y_encoded, test_size=0.2, random_state=42, stratify=y
)

# 4. Feature Scaling (Standardization)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 5. Build the ANN Architecture for Multiclass Classification
model = Sequential([
    # Input & Hidden Layer 1: 16 neurons with ReLU activation
    Dense(16, activation='relu', input_shape=(X_train.shape[1],)),

    # Hidden Layer 2: 12 neurons with ReLU activation
    Dense(12, activation='relu'),

    # Output Layer: 3 neurons (for 3 flower species) with Softmax activation
    Dense(3, activation='softmax')
])

# 6. Compile the Model using Categorical Cross-Entropy Loss
model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

# 7. Train the Model
print("Training the Iris Classification ANN...")
history = model.fit(
    X_train_scaled, y_train,
    epochs=100,
    batch_size=8,
    validation_split=0.1,
    verbose=0
)

# 8. Evaluate Model Accuracy on Test Set
test_loss, test_accuracy = model.evaluate(X_test_scaled, y_test, verbose=0)
print(f"\nTest Classification Accuracy: {test_accuracy * 100:.2f}%")

# 9. Predict Flower Species on Test Samples
y_pred_probs = model.predict(X_test_scaled, verbose=0)
y_pred_classes = np.argmax(y_pred_probs, axis=1)
y_true_classes = np.argmax(y_test, axis=1)

print("\nConfusion Matrix:\n", confusion_matrix(y_true_classes, y_pred_classes))
print("\nClassification Report:\n", classification_report(y_true_classes, y_pred_classes, target_names=target_names))

print("--- Sample Predictions vs Actual Species ---")
for i in range(5):
    pred_species = target_names[y_pred_classes[i]]
    actual_species = target_names[y_true_classes[i]]
    print(f"Sample {i+1} -> Predicted: {pred_species:<10} | Actual: {actual_species}")
