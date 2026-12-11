import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense

# 1. Load the California Housing Dataset
housing = fetch_california_housing()
X = housing.data
y = housing.target  # Target values are in units of $100,000

# 2. Split into Training (80%) and Testing (20%) Sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 3. Feature Scaling (Standardization)
# Neural networks converge much faster when numerical features have mean=0 and std=1
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 4. Build the ANN Regression Architecture
model = Sequential([
    # Input & Hidden Layer 1: 64 neurons with ReLU activation
    Dense(64, activation='relu', input_shape=(X_train.shape[1],)),

    # Hidden Layer 2: 32 neurons with ReLU activation
    Dense(32, activation='relu'),

    # Output Layer: 1 neuron with Linear activation for continuous price prediction
    Dense(1, activation='linear')
])

# 5. Compile the Model using MSE Loss and Adam Optimizer
model.compile(
    optimizer='adam',
    loss='mean_squared_error',
    metrics=['mae']
)

# 6. Train the Model
print("Training the House Price Prediction ANN...")
history = model.fit(
    X_train_scaled, y_train,
    epochs=50,
    batch_size=32,
    validation_split=0.1,
    verbose=1
)

# 7. Predict on Test Data and Calculate Evaluation Metrics
y_pred = model.predict(X_test_scaled).flatten()

mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))

print("\n--- Evaluation Metrics (in $100,000 units) ---")
print(f"Mean Absolute Error (MAE)      : {mae:.4f} (~${mae * 100000:,.2f})")
print(f"Root Mean Squared Error (RMSE) : {rmse:.4f} (~${rmse * 100000:,.2f})")

# 8. Compare Sample Predicted Prices vs Actual Prices
print("\n--- Sample Predictions vs Actual Prices ---")
for i in range(5):
    actual_usd = y_test[i] * 100000
    pred_usd = y_pred[i] * 100000
    print(f"House {i+1} -> Predicted: ${pred_usd:,.2f} | Actual: ${actual_usd:,.2f}")

# 9. Visualize Actual vs Predicted House Prices
plt.figure(figsize=(7, 5))
plt.scatter(y_test[:200], y_pred[:200], alpha=0.6, color='teal')
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
plt.xlabel("Actual Price ($100,000s)")
plt.ylabel("Predicted Price ($100,000s)")
plt.title("Actual vs. Predicted House Prices (ANN Regression)")
plt.grid(True)
plt.show()
