import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import yfinance as yf
from src.features import build_features
from src.model import sigmoid
from src.train import train_model


print("Downloading stock data...")
df = yf.download("AAPL", start="2019-01-01", end="2024-01-01")
df.to_csv("data/AAPL.csv")
print(f"Data shape: {df.shape}")


X, y, data = build_features(df)


X = (X - X.mean(axis=0)) / X.std(axis=0)


split = int(0.8 * len(X))
X_train, X_test = X[:split], X[split:]
y_train, y_test = y[:split], y[split:]
print(f"Train size: {len(X_train)} | Test size: {len(X_test)}")


w, b, costs = train_model(X_train, y_train)


z = X_test @ w + b
predictions = (sigmoid(z) >= 0.5).astype(int)


accuracy = np.mean(predictions == y_test)
print(f"\n✅ Test Accuracy: {accuracy * 100:.2f}%")


plt.figure(figsize=(10, 4))
plt.plot(costs, color='blue', linewidth=2)
plt.xlabel("Iterations (x100)")
plt.ylabel("Cost")
plt.title("Training Cost Curve - AAPL Stock Predictor")
plt.grid(True)
plt.tight_layout()
plt.savefig("data/cost_curve.png")
plt.show()
print("Cost curve saved to data/cost_curve.png")