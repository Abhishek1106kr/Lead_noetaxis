// Logistic regression trained via full-batch gradient descent, implemented
// in C++ and exposed to Python with pybind11. Mirrors src/model.py exactly
// (same math, same update rule) so the two can be benchmarked fairly.
#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include <cmath>
#include <vector>
#include <stdexcept>

namespace py = pybind11;

// Numerically stable sigmoid: same branch-split trick as the NumPy version,
// so we never exponentiate a large positive number.
inline double sigmoid(double z) {
    if (z >= 0.0) {
        double e = std::exp(-z);
        return 1.0 / (1.0 + e);
    } else {
        double e = std::exp(z);
        return e / (1.0 + e);
    }
}

class LogisticRegressionCpp {
public:
    LogisticRegressionCpp(double lr = 0.1, int n_iters = 1000, bool verbose = false)
        : lr_(lr), n_iters_(n_iters), verbose_(verbose) {}

    LogisticRegressionCpp& fit(py::array_t<double, py::array::c_style | py::array::forcecast> X,
                                py::array_t<double, py::array::c_style | py::array::forcecast> y) {
        auto X_buf = X.unchecked<2>();
        auto y_buf = y.unchecked<1>();

        const py::ssize_t n_samples = X_buf.shape(0);
        const py::ssize_t n_features = X_buf.shape(1);
        if (y_buf.shape(0) != n_samples) {
            throw std::runtime_error("X and y have mismatched number of samples");
        }

        weights_.assign(n_features, 0.0);
        bias_ = 0.0;
        loss_history_.clear();
        loss_history_.reserve(n_iters_);

        std::vector<double> y_hat(n_samples);
        std::vector<double> dw(n_features);

        const double eps = 1e-15;

        for (int iter = 0; iter < n_iters_; ++iter) {
            // Forward pass: linear score -> probability, per sample.
            for (py::ssize_t i = 0; i < n_samples; ++i) {
                double z = bias_;
                for (py::ssize_t j = 0; j < n_features; ++j) {
                    z += X_buf(i, j) * weights_[j];
                }
                y_hat[i] = sigmoid(z);
            }

            // Binary cross-entropy loss (mean over samples), clipped away
            // from exactly 0/1 so log() never blows up.
            double loss = 0.0;
            for (py::ssize_t i = 0; i < n_samples; ++i) {
                double p = std::min(std::max(y_hat[i], eps), 1.0 - eps);
                double yi = y_buf(i);
                loss += -(yi * std::log(p) + (1.0 - yi) * std::log(1.0 - p));
            }
            loss /= static_cast<double>(n_samples);
            loss_history_.push_back(loss);

            // Gradient: dw = (1/n) * X^T (y_hat - y), db = (1/n) * sum(y_hat - y).
            std::fill(dw.begin(), dw.end(), 0.0);
            double db = 0.0;
            for (py::ssize_t i = 0; i < n_samples; ++i) {
                double error = y_hat[i] - y_buf(i);
                db += error;
                for (py::ssize_t j = 0; j < n_features; ++j) {
                    dw[j] += X_buf(i, j) * error;
                }
            }
            for (py::ssize_t j = 0; j < n_features; ++j) {
                dw[j] /= static_cast<double>(n_samples);
            }
            db /= static_cast<double>(n_samples);

            // Step downhill.
            for (py::ssize_t j = 0; j < n_features; ++j) {
                weights_[j] -= lr_ * dw[j];
            }
            bias_ -= lr_ * db;

            if (verbose_ && iter % 100 == 0) {
                py::print("iter ", iter, ": loss = ", loss);
            }
        }

        return *this;
    }

    py::array_t<double> predict_proba(py::array_t<double, py::array::c_style | py::array::forcecast> X) const {
        auto X_buf = X.unchecked<2>();
        const py::ssize_t n_samples = X_buf.shape(0);
        const py::ssize_t n_features = X_buf.shape(1);
        if (static_cast<py::ssize_t>(weights_.size()) != n_features) {
            throw std::runtime_error("model not fit, or feature count mismatch");
        }

        auto result = py::array_t<double>(n_samples);
        auto result_buf = result.mutable_unchecked<1>();
        for (py::ssize_t i = 0; i < n_samples; ++i) {
            double z = bias_;
            for (py::ssize_t j = 0; j < n_features; ++j) {
                z += X_buf(i, j) * weights_[j];
            }
            result_buf(i) = sigmoid(z);
        }
        return result;
    }

    py::array_t<double> predict(py::array_t<double, py::array::c_style | py::array::forcecast> X,
                                 double threshold = 0.5) const {
        py::array_t<double> proba = predict_proba(X);
        auto proba_buf = proba.unchecked<1>();
        py::ssize_t n = proba_buf.shape(0);
        auto result = py::array_t<double>(n);
        auto result_buf = result.mutable_unchecked<1>();
        for (py::ssize_t i = 0; i < n; ++i) {
            result_buf(i) = (proba_buf(i) >= threshold) ? 1.0 : 0.0;
        }
        return result;
    }

    std::vector<double> get_loss_history() const { return loss_history_; }
    std::vector<double> get_weights() const { return weights_; }
    double get_bias() const { return bias_; }

private:
    double lr_;
    int n_iters_;
    bool verbose_;
    std::vector<double> weights_;
    double bias_ = 0.0;
    std::vector<double> loss_history_;
};

PYBIND11_MODULE(logistic_regression_cpp, m) {
    m.doc() = "Logistic regression trained with full-batch gradient descent, implemented in C++.";

    m.def("sigmoid", &sigmoid, "Numerically stable sigmoid of a single double.");

    py::class_<LogisticRegressionCpp>(m, "LogisticRegressionCpp")
        .def(py::init<double, int, bool>(),
             py::arg("lr") = 0.1, py::arg("n_iters") = 1000, py::arg("verbose") = false)
        .def("fit", &LogisticRegressionCpp::fit)
        .def("predict_proba", &LogisticRegressionCpp::predict_proba)
        .def("predict", &LogisticRegressionCpp::predict, py::arg("X"), py::arg("threshold") = 0.5)
        .def_property_readonly("loss_history", &LogisticRegressionCpp::get_loss_history)
        .def_property_readonly("weights", &LogisticRegressionCpp::get_weights)
        .def_property_readonly("bias", &LogisticRegressionCpp::get_bias);
}
