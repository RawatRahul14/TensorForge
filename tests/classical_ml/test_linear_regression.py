# === Modules ===
import numpy as np
import pytest
from tensorforge import LinearRegression

### === Test Cases ===
def test_linear_regression_learns_relationship():
    X = np.array([[1], [2], [3], [4], [5]])
    y = np.array([2, 4, 6, 8, 10])

    model = LinearRegression(
        learning_rate = 0.01,
        epochs = 2000
    )

    model.fit(X, y)

    assert model.weights is not None

    assert model.weights[0] == pytest.approx(2, abs = 1e-2)
    assert model.bias == pytest.approx(0, abs = 1e-2)

## === Test Predictions ===
def test_prediction_shape():
    X = np.array([[1], [2], [3]])
    y = np.array([2, 4, 6])

    model = LinearRegression()
    model.fit(X, y)

    predictions = model.predict(X)

    assert predictions.shape == (3,)

### === Test Error Handling ===
def test_model_cannot_predict_before_training():
    model = LinearRegression()

    with pytest.raises(RuntimeError):
        model.predict(np.array([[1]]))

def test_invalid_learning_rate():

    with pytest.raises(ValueError):
        LinearRegression(learning_rate = 0)

def test_feature_mismatch():
    model = LinearRegression()
    model.fit(
        np.array([[1], [2], [3]]),
        np.array([2, 4, 6])
    )

    with pytest.raises(ValueError):
        model.predict(np.array([[1, 2]]))