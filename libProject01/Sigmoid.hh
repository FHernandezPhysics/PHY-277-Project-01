#pragma once

#include "Layer.hh"

// Element-wise logistic activation defined in the lecture notes:
// sigma(x) = 1 / (1 + exp(-x)).
class Sigmoid : public Layer {
private:
    double Func(double x) const;
    double Deriv(double x) const;

public:
    Sigmoid() = default;
    ~Sigmoid() override = default;

    // The lecture's class skeleton includes this argument, copied from ReLU,
    // although the stated sigmoid function has no slope parameter. Keep the
    // overload so the sample Sigmoid(0.01) construction remains source-compatible.
    explicit Sigmoid(double /*unused*/);

    Vector& PropagateForward(Vector& in) override;
    Vector& PropagateBackward(Vector& gradChain, double learningRate) override;
};
