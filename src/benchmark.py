"""Compare the pure-NumPy LogisticRegressionScratch against the C++
(pybind11) LogisticRegressionCpp: same algorithm, same hyperparameters --
verify they agree numerically, then time both.

Requires the C++ extension to be built first:
    cmd /c build_cpp.bat   (from the project root, on Windows + MSVC)
"""
import time

import numpy as np

from src.data import load_data
from src.model import LogisticRegressionScratch

try:
    import logistic_regression_cpp as lrc
except ImportError as e:
    raise SystemExit(
        "logistic_regression_cpp extension not found. Build it first with:\n"
        "    cmd /c build_cpp.bat\n"
        f"(import error: {e})"
    )


def time_it(fn, *args, **kwargs):
    start = time.perf_counter()
    result = fn(*args, **kwargs)
    elapsed = time.perf_counter() - start
    return result, elapsed


def main():
    X_train, X_test, y_train, y_test, _ = load_data()
    y_train_f = y_train.astype(float)

    lr, n_iters = 0.1, 2000

    print(f"Training on {X_train.shape[0]} samples, {X_train.shape[1]} features, "
          f"{n_iters} iterations.\n")

    # --- NumPy version ---
    numpy_model = LogisticRegressionScratch(lr=lr, n_iters=n_iters)
    _, numpy_time = time_it(numpy_model.fit, X_train, y_train)
    numpy_proba = numpy_model.predict_proba(X_test)

    # --- C++ version ---
    cpp_model = lrc.LogisticRegressionCpp(lr=lr, n_iters=n_iters)
    _, cpp_time = time_it(cpp_model.fit, X_train, y_train_f)
    cpp_proba = cpp_model.predict_proba(X_test)

    # --- Correctness: both should land on (essentially) the same weights ---
    weight_diff = np.max(np.abs(numpy_model.weights - np.array(cpp_model.weights)))
    bias_diff = abs(numpy_model.bias - cpp_model.bias)
    proba_diff = np.max(np.abs(numpy_proba - cpp_proba))
    final_loss_diff = abs(numpy_model.loss_history[-1] - cpp_model.loss_history[-1])

    print("-- Correctness (NumPy vs C++ should match closely) --")
    print(f"max |weight difference|: {weight_diff:.2e}")
    print(f"|bias difference|:       {bias_diff:.2e}")
    print(f"max |proba difference|:  {proba_diff:.2e}")
    print(f"|final loss difference|: {final_loss_diff:.2e}")

    print("\n-- Timing --")
    print(f"NumPy fit():  {numpy_time:.4f} s")
    print(f"C++   fit():  {cpp_time:.4f} s")
    if cpp_time > 0:
        print(f"Speedup (NumPy time / C++ time): {numpy_time / cpp_time:.2f}x")

    assert weight_diff < 1e-6, "Weights diverged between implementations!"
    assert bias_diff < 1e-6, "Bias diverged between implementations!"
    print("\nPASS: C++ and NumPy implementations agree.")


if __name__ == "__main__":
    main()
