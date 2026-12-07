#include "LossFunction.hh"

#include <cmath>
#include <stdexcept>
#include <string>

namespace {
void RequireSameSize(const Vector& truth, const Vector& predicted, const char* function) {
    if (truth.size() != predicted.size()) {
        throw std::invalid_argument(std::string(function) + ": truth and prediction dimensions do not match");
    }
    if (truth.size() == 0) {
        throw std::invalid_argument(std::string(function) + ": vectors cannot be empty");
    }
}

double ClampProbability(double p) {
    constexpr double tiny = 1.0e-16;
    if (p < tiny) return tiny;
    if (p > 1.0 - tiny) return 1.0 - tiny;
    return p;
}
}

double LossFunction::Evaluate(Vector& truth, Vector& predicted) {
    (void)truth;
    (void)predicted;
    return 0.0;
}

Vector LossFunction::Gradient(Vector& truth, Vector& predicted) {
    (void)predicted;
    return truth;
}

double LeastSquares::Evaluate(Vector& truth, Vector& predicted) {
    RequireSameSize(truth, predicted, "LeastSquares::Evaluate");
    double result = 0.0;
    for (int i = 0; i < truth.size(); ++i) {
        const double residual = truth(i) - predicted(i);
        result += residual * residual;
    }
    return result;
}

Vector LeastSquares::Gradient(Vector& truth, Vector& predicted) {
    RequireSameSize(truth, predicted, "LeastSquares::Gradient");
    Vector gradient = VectorSubtraction(predicted, truth);
    return VectorTimesScalar(gradient, 2.0);
}

double BinaryCrossEntropy::Evaluate(Vector& truth, Vector& predicted) {
    RequireSameSize(truth, predicted, "BinaryCrossEntropy::Evaluate");
    double result = 0.0;
    for (int i = 0; i < truth.size(); ++i) {
        const double p = ClampProbability(predicted(i));
        result += truth(i) * std::log(p)
                  + (1.0 - truth(i)) * std::log(1.0 - p);
    }
    return -result / static_cast<double>(truth.size());
}

Vector BinaryCrossEntropy::Gradient(Vector& truth, Vector& predicted) {
    RequireSameSize(truth, predicted, "BinaryCrossEntropy::Gradient");
    Vector gradient(truth.size());
    for (int i = 0; i < truth.size(); ++i) {
        const double p = ClampProbability(predicted(i));
        // This is dL/dp from the lecture implementation. The 1/N factor in
        // Evaluate is omitted here, as in the supplied lecture code.
        gradient(i) = (p - truth(i)) / (p * (1.0 - p));
    }
    return gradient;
}
