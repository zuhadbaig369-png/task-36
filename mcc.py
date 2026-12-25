import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
from sklearn.preprocessing import StandardScaler

df = pd.read_csv("unconv_MV_v5.csv")
df["target"] = pd.qcut( df["Prod"], q=3, labels=[0, 1, 2]).astype(int)
features = ["Por", "Perm", "AI", "Brittle", "TOC", "VR"]
X = df[features].values
Y = df["target"].values
X_train, X_test, Y_train, Y_test = train_test_split( X, Y, test_size=0.2, random_state=42, stratify=Y)
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)
model = LogisticRegression(max_iter=1000)

model.fit(X_train, Y_train)

Y_pred = model.predict(X_test)
accuracy = accuracy_score(Y_test, Y_pred)

print("Predicted Classes:")
print(Y_pred)
print("\nActual Classes:")
print(Y_test)
print("\nModel Accuracy:", accuracy)
print("\nAccuracy Percentage:", accuracy * 100, "%")
print("\nClassification Report:")
print(classification_report(Y_test, Y_pred))
plt.figure(figsize=(8, 5))
plt.scatter( range(len(Y_test)), Y_test, color="blue", label="Actual")
plt.scatter(range(len(Y_pred)), Y_pred, color="red", marker="x", label="Predicted")
plt.xlabel("Test Samples")
plt.ylabel("Production Class")
plt.title("Multiclass Classification Predictions")
plt.yticks([0, 1, 2])
plt.legend()
plt.grid(True)
plt.show()