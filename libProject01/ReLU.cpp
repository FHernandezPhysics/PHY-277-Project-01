#include "ReLU.hh"

#include <algorithm>
#include <stdexcept>

ReLU::ReLU(double a) : alpha(a) {
    if (alpha < 0.0 || alpha >= 1.0) {
        throw std::invalid_argument("Leaky ReLU alpha must be in [0, 1)");
    }
}

double ReLU::Func(double x) const {
    return std::max(alpha * x, x);
}

double ReLU::Deriv(double x) const {
    return x < 0.0 ? alpha : 1.0;
}

Vector& ReLU::PropagateForward(Vector& in) {
    inputResponse = in;
    outputResponse = in;
    for (int i = 0; i < inputResponse.size(); ++i) {
        outputResponse(i) = Func(inputResponse(i));
    }
    return outputResponse;
}

Vector& ReLU::PropagateBackward(Vector& gradChain, double learningRate) {
    (void)learningRate;
    if (gradChain.size() != inputResponse.size()) {
        throw std::invalid_argument("ReLU backward gradient has the wrong dimension");
    }
    downstreamGradient = gradChain;
    layerGradient = gradChain;
    for (int i = 0; i < layerGradient.size(); ++i) {
        layerGradient(i) *= Deriv(inputResponse(i));
    }
    return layerGradient;
}
