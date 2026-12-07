#include "LinearLayer.hh"

#include <random>
#include <stdexcept>

LinearLayer::LinearLayer(int inputs, int outputs, int seed)
    : weights(outputs, inputs), biases(outputs) {
    if (inputs <= 0 || outputs <= 0) {
        throw std::invalid_argument("LinearLayer dimensions must be positive");
    }

    std::ranlux48 prng(static_cast<unsigned long long>(seed));
    std::uniform_real_distribution<double> uniform(-1.0, 1.0);

    for (int row = 0; row < outputs; ++row) {
        biases(row) = uniform(prng);
        for (int column = 0; column < inputs; ++column) {
            weights(row, column) = uniform(prng);
        }
    }
}

Vector& LinearLayer::PropagateForward(Vector& in) {
    if (weights.Cols() != in.size()) {
        throw std::invalid_argument("LinearLayer input has the wrong dimension");
    }
    inputResponse = in;
    outputResponse = MatrixTimesVector(weights, inputResponse);
    outputResponse = VectorAddition(outputResponse, biases);
    return outputResponse;
}

Vector& LinearLayer::PropagateBackward(Vector& gradChain, double learningRate) {
    if (gradChain.size() != weights.Rows()) {
        throw std::invalid_argument("LinearLayer downstream gradient has the wrong dimension");
    }
    if (inputResponse.size() != weights.Cols()) {
        throw std::logic_error("LinearLayer::PropagateBackward called before PropagateForward");
    }

    downstreamGradient = gradChain;

    // Compute dL/d(input) using the pre-update weights.
    layerGradient = TransposeTimesVector(weights, downstreamGradient);

    for (int row = 0; row < weights.Rows(); ++row) {
        biases(row) -= learningRate * downstreamGradient(row);
        for (int column = 0; column < weights.Cols(); ++column) {
            weights(row, column) -= learningRate * downstreamGradient(row) * inputResponse(column);
        }
    }
    return layerGradient;
}

Matrix& LinearLayer::GetWeights() noexcept { return weights; }
const Matrix& LinearLayer::GetWeights() const noexcept { return weights; }
Vector& LinearLayer::GetBiases() noexcept { return biases; }
const Vector& LinearLayer::GetBiases() const noexcept { return biases; }
