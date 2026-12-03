# === Python Modules ===
import numpy as np

# === Linear Regression ===
class LinearRegression:
    def __init__(
            self,
            learning_rate: float = 0.01,
            epochs: int = 1000
    ) -> None:
        """
        Linear Regression Constructor

        Args:
            learning_rate (float): The learning rate for gradient descent.
            epochs (int): The number of iterations for training.
        """
        ## === Error Handling ===
        if learning_rate <= 0:
            raise ValueError("Learning rate must be positive.")

        if epochs <= 0:
            raise ValueError("Number of epochs must be positive.")

        ## === Initialization ===
        self.learning_rate = learning_rate
        self.epochs = epochs

        self.weights: np.ndarray | None = None
        self.bias: float | None = None

        self.loss_history: list[float] = []

    def _initialize_parameters(self, n_features: int) -> None:
        """
        Initialize weights and bias to zeros.

        Args:
            n_features (int): The number of features in the input data.
        """
        ## === Error Handling ===
        if n_features <= 0:
            raise ValueError("Number of features must be positive.")

        ## === Initialization ===
        self.weights = np.zeros(n_features, dtype = np.float64)
        self.bias = 0.0

    def _forward(self, X: np.ndarray) -> np.ndarray:
        """
        Perform the forward pass to compute predictions.

        Args:
            X (np.ndarray): Input data of shape (n_samples, n_features).
        """
        ## === Computation ===
        return X @ self.weights + self.bias

    def _compute_loss(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """
        Compute the Mean Squared Error (MSE) loss.

        Args:
            y_true (np.ndarray): True target values of shape (n_samples,).
            y_pred (np.ndarray): Predicted values of shape (n_samples,).
        """
        ## === Error Handling ===
        if (y_true.shape != y_pred.shape):
            raise ValueError("Shapes of true and predicted values must match.")

        ## === Computation ===
        return float(np.mean((y_true - y_pred) ** 2))

    def _compute_gradients(self, X: np.ndarray, y_true: np.ndarray, y_pred: np.ndarray) -> tuple[np.ndarray, float]:
        """
        Compute gradients of the loss with respect to weights and bias.

        Args:
            X (np.ndarray): Input data of shape (n_samples, n_features).
            y_true (np.ndarray): True target values of shape (n_samples,).
            y_pred (np.ndarray): Predicted values of shape (n_samples,).

        returns:
            tuple[np.ndarray, float]: Gradients for weights and bias.
        """
        ### === Error Handling ===
        if (y_true.shape != y_pred.shape):
            raise ValueError("Shapes of true and predicted values must match.")

        ### === Computation ===
        n_samples = X.shape[0]
        error = y_pred - y_true

        dw = (2 / n_samples) * (X.T @ error)
        db = float((2 / n_samples) * np.sum(error))

        return dw, db

    def _update_parameters(self, dw: np.ndarray, db: float) -> None:
        """
        Update weights and bias using the computed gradients.

        Args:
            dw (np.ndarray): Gradient of the loss with respect to weights.
            db (float): Gradient of the loss with respect to bias.
        """
        ## === Error Handling ===
        if self.weights is None or self.bias is None:
            raise ValueError("Weights and bias must be initialized before updating.")

        ## === Update Parameters ===
        self.weights -= self.learning_rate * dw
        self.bias -= self.learning_rate * db

    def fit(self, X: np.ndarray, y: np.ndarray) -> "LinearRegression":
        """
        Train the Linear Regression model using gradient descent.

        Args:
            X (np.ndarray): Input data of shape (n_samples, n_features).
            y (np.ndarray): True target values of shape (n_samples,).
        """
        ## === Making Data Compatible ===
        X = np.asarray(X, dtype = np.float64)
        y = np.asarray(y, dtype = np.float64).reshape(-1)

        ## === Error Handling ===
        if X.ndim != 2:
            raise ValueError("X must be a 2D array.")

        if X.shape[0] != y.shape[0]:
            raise ValueError("X and y must have equal sample counts.")

        if X.shape[0] == 0 or X.shape[1] == 0:
            raise ValueError("X cannot be empty.")

        if not np.isfinite(X).all() or not np.isfinite(y).all():
            raise ValueError("X and y must contain finite values.")

        ## === Initialization ===
        n_samples, n_features = X.shape
        self._initialize_parameters(n_features)
        self.loss_history = []

        ## === Training Loop ===
        for _ in range(self.epochs):

            ## === Prediction ===
            y_pred = self._forward(X)

            ## === Loss Computation ===
            loss = self._compute_loss(y, y_pred)
            self.loss_history.append(loss)

            ## === Gradient Computation ===
            dw, db = self._compute_gradients(X, y, y_pred)

            ## === Parameter Update ===
            self._update_parameters(dw, db)

        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Predict target values for given input data.

        Args:
            X (np.ndarray): Input data of shape (n_samples, n_features).

        Returns:
            np.ndarray: Predicted target values of shape (n_samples,).
        """
        ## === Error Handling ===
        if self.weights is None:
            raise RuntimeError("Model must be fitted before prediction.")

        ### === Making Data Compatible ===
        X = np.asarray(X, dtype=np.float64)

        ### === Error Handling ===
        if X.ndim != 2:
            raise ValueError("X must be a 2D array.")

        if X.shape[1] != self.weights.shape[0]:
            raise ValueError("Feature count does not match training data.")

        if not np.isfinite(X).all():
            raise ValueError("X must contain finite values.")

        ### === Prediction ===
        return self._forward(X)