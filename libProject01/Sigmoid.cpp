#include "Sigmoid.hh"

#include <cmath>
#include <stdexcept>

Sigmoid::Sigmoid(double /*unused*/) {}

double Sigmoid::Func(double x) const {
    // Evaluate the logistic function without overflowing exp for large |x|.
    if (x >= 0.0) {
        const double e = std::exp(-x);
        return 1.0 / (1.0 + e);
    }
    const double e = std::exp(x);
    return e / (1.0 + e);
}

double Sigmoid::Deriv(double x) const {
    const double value = Func(x);
    return value * (1.0 - value);
}

Vector& Sigmoid::PropagateForward(Vector& in) {
    inputResponse = in;
    outputResponse = in;
    for (int i = 0; i < inputResponse.size(); ++i) {
        outputResponse(i) = Func(inputResponse(i));
    }
    return outputResponse;
}

Vector& Sigmoid::PropagateBackward(Vector& gradChain, double learningRate) {
    (void)learningRate;
    if (gradChain.size() != inputResponse.size()) {
        throw std::invalid_argument("Sigmoid backward gradient has the wrong dimension");
    }
    downstreamGradient = gradChain;
    layerGradient = gradChain;
    for (int i = 0; i < layerGradient.size(); ++i) {
        layerGradient(i) *= Deriv(inputResponse(i));
    }
    return layerGradient;
}
