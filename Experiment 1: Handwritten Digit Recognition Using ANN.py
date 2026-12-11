import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.datasets import mnist
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Flatten

# 1. Load and Preprocess the MNIST Dataset
(x_train, y_train), (x_test, y_test) = mnist.load_data()

# Normalize pixel values from [0, 255] to [0, 1] for faster convergence
x_train = x_train.astype('float32') / 255.0
x_test = x_test.astype('float32') / 255.0

# 2. Build the Artificial Neural Network (ANN) Architecture
model = Sequential([
    # Input Layer: Flattens 28x28 2D images into a 784-element 1D vector
    Flatten(input_shape=(28, 28)),

    # Hidden Layer 1: 128 neurons with ReLU activation
    Dense(128, activation='relu'),

    # Hidden Layer 2: 64 neurons with ReLU activation
    Dense(64, activation='relu'),

    # Output Layer: 10 neurons (for digits 0-9) with Softmax activation
    Dense(10, activation='softmax')
])

# 3. Compile the Model (Configures Backpropagation & Loss)
model.compile(
    optimizer='adam',                         # Optimization algorithm for weight updates
    loss='sparse_categorical_crossentropy',   # Loss function for integer labels (0-9)
    metrics=['accuracy']                      # Metric to evaluate performance
)

# 4. Train the Model
print("Training the ANN...")
history = model.fit(x_train, y_train, epochs=10, batch_size=32, validation_split=0.1)

# 5. Evaluate Classification Accuracy on Test Data
test_loss, test_accuracy = model.evaluate(x_test, y_test, verbose=0)
print(f"\nTest Classification Accuracy: {test_accuracy * 100:.2f}%")

# 6. Predict Handwritten Digits on Sample Test Images
predictions = model.predict(x_test[:5])
predicted_digits = np.argmax(predictions, axis=1)

print("\nSample Predictions vs Actual Labels:")
for i in range(5):
    print(f"Image {i+1} -> Predicted: {predicted_digits[i]} | Actual: {y_test[i]}")

# Optional: Visualize the first test image and its prediction
plt.imshow(x_test[0], cmap='gray')
plt.title(f"Predicted: {predicted_digits[0]}, Actual: {y_test[0]}")
plt.axis('off')
plt.show()
