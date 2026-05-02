import numpy as np

def sigmoid(z):
    return 1 / (1 + np.exp(-z))

def compute_cost(X, y, w, b, lambda_=0.1):
    m = X.shape[0]
    z = X @ w + b
    f = sigmoid(z)
    cost = -np.mean(y * np.log(f) + (1 - y) * np.log(1 - f))
    reg_cost = (lambda_ / (2 * m)) * np.sum(w**2)
    return cost + reg_cost

def compute_gradient(X, y, w, b, lambda_=0.1):
    m = X.shape[0]
    z = X @ w + b
    f = sigmoid(z)
    error = f - y
    dj_dw = (X.T @ error) / m + (lambda_ / m) * w
    dj_db = np.mean(error)
    return dj_db, dj_dw

def gradient_descent(X, y, w, b, alpha=0.01, lambda_=0.1, iterations=1000):
    costs = []
    for i in range(iterations):
        dj_db, dj_dw = compute_gradient(X, y, w, b, lambda_)
        w = w - alpha * dj_dw
        b = b - alpha * dj_db
        if i % 100 == 0:
            cost = compute_cost(X, y, w, b, lambda_)
            costs.append(cost)
            print(f"Iteration {i}: Cost = {cost:.4f}")
    return w, b, costs