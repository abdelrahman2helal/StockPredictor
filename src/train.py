import numpy as np
from src.model import gradient_descent, compute_cost

def train_model(X_train, y_train):
    w = np.zeros(X_train.shape[1])
    b = 0.0

    print("Training model...")
    w, b, costs = gradient_descent(
        X_train, y_train, w, b,
        alpha=0.01,
        lambda_=0.1,
        iterations=1000
    )
    print("Training complete!")
    return w, b, costs