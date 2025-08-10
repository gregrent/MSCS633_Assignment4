##########################################
# MSCS 633 Assignment 4
# Unsupervised fraud detection using PyOD 
##########################################

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from pyod.models.auto_encoder import AutoEncoder
from pyod.utils.data import evaluate_print
from sklearn.metrics import classification_report, confusion_matrix

# === 2. Load Dataset ===
df = pd.read_csv("creditcard.csv") # Note: This path will depend on the data file being tested

print(df.info())
print(df['Class'].value_counts())

# === 3. Preprocessing ===

# Separate features and labels
X = df.drop(['Class'], axis=1)
y = df['Class']

# Scale 'Time' and 'Amount' columns
scaler = StandardScaler()
X[['Time', 'Amount']] = scaler.fit_transform(X[['Time', 'Amount']])

# === 4. Train-Test Split ===
# Note: We train the AutoEncoder on only the normal (non-fraud) data

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

X_train_norm = X_train[y_train == 0]  # Train only on non-fraud

# === 5. Build and Train AutoEncoder ===
clf = AutoEncoder(hidden_neuron_list=[32, 16, 16, 32], contamination=0.0017, random_state=42)

clf.fit(X_train_norm)

# === 6. Predict and Evaluate ===
y_test_scores = clf.decision_function(X_test)  # Outlier scores
y_test_preds = clf.predict(X_test)  # 0: normal, 1: fraud

evaluate_print("AutoEncoder", y_test, y_test_scores)

# === 7. Confusion Matrix and Classification Report ===
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_test_preds))

print("\nClassification Report:")
print(classification_report(y_test, y_test_preds))

# === 8. Visualize Anomaly Scores ===
sns.histplot(y_test_scores, bins=50, kde=True)
plt.title("Distribution of Anomaly Scores (Reconstruction Error)")
plt.xlabel("Anomaly Score")
plt.ylabel("Frequency")
plt.show()