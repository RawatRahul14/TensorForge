## === Modules ===
import numpy as np
from tensorforge import LinearRegression

## === Sample Data ===
X = np.array([
    [1],
    [2],
    [3],
    [4],
    [5]
], dtype = np.float64)

y = np.array([2, 4, 6, 8, 10], dtype = np.float64)

### === Model Initialization and Training ===
model = LinearRegression(
    learning_rate=0.01,
    epochs=2000
)

model.fit(X, y)

### === Model Evaluation ===
print("Weights:", model.weights)
print("Bias:", model.bias)

print("Predictions:", model.predict(X))

print("Prediction for 6:", model.predict(
    np.array([[6]])
))

print("Final recorded loss:", model.loss_history[-1])