#include "HyperbolicTangent.hh"

#include <cmath>
#include <stdexcept>

double HyperbolicTangent::Func(double x) const {
    return std::tanh(x);
}

double HyperbolicTangent::Deriv(double x) const {
    const double value = Func(x);
    return 1.0 - value * value;
}

Vector& HyperbolicTangent::PropagateForward(Vector& in) {
    inputResponse = in;
    outputResponse = in;
    for (int i = 0; i < inputResponse.size(); ++i) {
        outputResponse(i) = Func(inputResponse(i));
    }
    return outputResponse;
}

Vector& HyperbolicTangent::PropagateBackward(Vector& gradChain, double learningRate) {
    (void)learningRate;
    if (gradChain.size() != inputResponse.size()) {
        throw std::invalid_argument("HyperbolicTangent backward gradient has the wrong dimension");
    }
    downstreamGradient = gradChain;
    layerGradient = gradChain;
    for (int i = 0; i < layerGradient.size(); ++i) {
        layerGradient(i) *= Deriv(inputResponse(i));
    }
    return layerGradient;
}
