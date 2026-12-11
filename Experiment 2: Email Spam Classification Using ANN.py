import numpy as np
import pandas as pd
import re
import urllib.request
import zipfile
import os
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout

# 1. Download and Load the Dataset Directly from UCI Repository
url = "https://archive.ics.uci.edu/ml/machine-learning-databases/00228/smsspamcollection.zip"
zip_path = "smsspamcollection.zip"

if not os.path.exists("SMSSpamCollection"):
    urllib.request.urlretrieve(url, zip_path)
    with zipfile.ZipFile(zip_path, 'r') as zip_ref:
        zip_ref.extractall(".")

# The official UCI file is tab-separated with no header
df = pd.read_csv('SMSSpamCollection', sep='\t', names=['label', 'text'])

# Encode labels: ham (non-spam) -> 0, spam -> 1
df['label'] = df['label'].map({'ham': 0, 'spam': 1})

# Basic text cleaning function
def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-z0-9\s]', '', text)  # Remove punctuation and special characters
    return text.strip()

df['clean_text'] = df['text'].apply(clean_text)

# 2. Train-Test Split (80% Training, 20% Testing)
X_train_raw, X_test_raw, y_train, y_test = train_test_split(
    df['clean_text'], df['label'], test_size=0.2, random_state=42, stratify=df['label']
)

# 3. Feature Extraction using TF-IDF
tfidf = TfidfVectorizer(max_features=3000, stop_words='english')
X_train = tfidf.fit_transform(X_train_raw).toarray()
X_test = tfidf.transform(X_test_raw).toarray()

# 4. Build the ANN Architecture for Binary Classification
model = Sequential([
    Dense(64, activation='relu', input_shape=(X_train.shape[1],)),
    Dropout(0.3),
    Dense(32, activation='relu'),
    Dense(1, activation='sigmoid')
])

# 5. Compile the Model
model.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy']
)

# 6. Train the Model
print("Training the Spam Classification ANN...")
model.fit(X_train, y_train, epochs=10, batch_size=32, validation_split=0.1, verbose=1)

# 7. Predict and Evaluate
y_pred_probs = model.predict(X_test)
y_pred = (y_pred_probs >= 0.5).astype(int)

cm = confusion_matrix(y_test, y_pred)
acc = accuracy_score(y_test, y_pred)
prec = precision_score(y_test, y_pred)
rec = recall_score(y_test, y_pred)

print("\n--- Evaluation Results ---")
print("Confusion Matrix:\n", cm)
print(f"Accuracy : {acc * 100:.2f}%")
print(f"Precision: {prec * 100:.2f}%")
print(f"Recall   : {rec * 100:.2f}%")

# 8. Test on Custom Sample Messages
sample_messages = [
    "Congratulations! You've won a $1,000 Walmart gift card. Click here to claim now!",
    "Hey, are we still meeting at the library at 4 PM for DBMS prep?"
]
sample_cleaned = [clean_text(msg) for msg in sample_messages]
sample_vec = tfidf.transform(sample_cleaned).toarray()
sample_preds = (model.predict(sample_vec) >= 0.5).astype(int)

print("\n--- Sample Predictions ---")
for msg, pred in zip(sample_messages, sample_preds):
    tag = "SPAM" if pred[0] == 1 else "NON-SPAM (HAM)"
    print(f"[{tag}] -> {msg}")
