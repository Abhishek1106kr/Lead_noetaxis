"""Logistic regression from scratch, trained with full-batch gradient descent.

No sklearn or other ML library is used here -- only NumPy. The goal is to
make the math explicit: the sigmoid link function, the binary cross-entropy
(log) loss, and the gradient of that loss with respect to the weights/bias.
"""
import numpy as np


def sigmoid(z: np.ndarray) -> np.ndarray:
    """Numerically stable sigmoid: squashes any real number into (0, 1).

    sigmoid(z) = 1 / (1 + e^-z). Computed with np.where so we never
    exponentiate a large positive number (which would overflow).
    """
    # For z >= 0: 1 / (1 + e^-z) is safe (e^-z shrinks toward 0).
    # For z < 0: rewrite as e^z / (1 + e^z) so e^z shrinks toward 0 instead
    # of e^-z blowing up.
    positive = z >= 0
    z_safe = np.where(positive, -z, z)  # always exponentiate a <= 0 value
    exp_z = np.exp(z_safe)
    return np.where(positive, 1.0 / (1.0 + exp_z), exp_z / (1.0 + exp_z))


def _binary_cross_entropy(y: np.ndarray, y_hat: np.ndarray, eps: float = 1e-15) -> float:
    """Mean log loss: penalizes confident-and-wrong predictions heavily.

    loss = -mean( y*log(y_hat) + (1-y)*log(1-y_hat) )
    Clip y_hat away from exactly 0/1 so log(0) never happens.
    """
    y_hat = np.clip(y_hat, eps, 1 - eps)
    return float(-np.mean(y * np.log(y_hat) + (1 - y) * np.log(1 - y_hat)))


class LogisticRegressionScratch:
    """Binary logistic regression fit via vanilla (full-batch) gradient descent."""

    def __init__(self, lr: float = 0.1, n_iters: int = 1000, verbose: bool = False):
        self.lr = lr
        self.n_iters = n_iters
        self.verbose = verbose
        self.weights = None
        self.bias = None
        self.loss_history = []

    def fit(self, X: np.ndarray, y: np.ndarray) -> "LogisticRegressionScratch":
        n_samples, n_features = X.shape

        # Start from zero weights/bias -- gradient descent will move us
        # toward the minimum of the loss from here.
        self.weights = np.zeros(n_features)
        self.bias = 0.0
        self.loss_history = []

        for i in range(self.n_iters):
            # Forward pass: linear score -> probability via sigmoid.
            z = X @ self.weights + self.bias
            y_hat = sigmoid(z)

            loss = _binary_cross_entropy(y, y_hat)
            self.loss_history.append(loss)

            # Gradient of the mean BCE loss w.r.t. weights/bias.
            # The (y_hat - y) term is the prediction error for each sample;
            # it falls out neatly because sigmoid's derivative cancels with
            # the 1/y_hat, 1/(1-y_hat) terms from the log-loss derivative.
            error = y_hat - y  # shape (n_samples,)
            dw = (1 / n_samples) * (X.T @ error)
            db = (1 / n_samples) * np.sum(error)

            # Step downhill: move weights/bias opposite the gradient.
            self.weights -= self.lr * dw
            self.bias -= self.lr * db

            if self.verbose and i % 100 == 0:
                print(f"iter {i}: loss = {loss:.6f}")

        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """P(y=1 | x) for each sample, as a 1D array."""
        z = X @ self.weights + self.bias
        return sigmoid(z)

    def predict(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        """Hard 0/1 class predictions by thresholding predict_proba."""
        return (self.predict_proba(X) >= threshold).astype(int)


if __name__ == "__main__":
    from src.data import load_data

    X_train, X_test, y_train, y_test, feature_names = load_data()

    model = LogisticRegressionScratch(lr=0.1, n_iters=1000, verbose=True)
    model.fit(X_train, y_train)

    train_preds = model.predict(X_train)
    train_acc = np.mean(train_preds == y_train)

    print("Final train accuracy:", train_acc)
    print("First loss:", model.loss_history[0])
    print("Last loss:", model.loss_history[-1])
    print("Loss decreased:", model.loss_history[-1] < model.loss_history[0])
