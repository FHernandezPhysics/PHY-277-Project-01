#pragma once

#include "Layer.hh"
#include "Matrix.hh"

// Fully connected layer: output = weights * input + biases.
class LinearLayer : public Layer {
protected:
    Matrix weights;
    Vector biases;

public:
    LinearLayer() = default;
    ~LinearLayer() override = default;

    LinearLayer(int inputs, int outputs, int seed);

    Vector& PropagateForward(Vector& in) override;
    Vector& PropagateBackward(Vector& gradChain, double learningRate) override;

    Matrix& GetWeights() noexcept;
    const Matrix& GetWeights() const noexcept;
    Vector& GetBiases() noexcept;
    const Vector& GetBiases() const noexcept;

    // Compatibility with the singular field name used in one slide.
    Vector& GetBias() noexcept { return GetBiases(); }
    const Vector& GetBias() const noexcept { return GetBiases(); }
};
