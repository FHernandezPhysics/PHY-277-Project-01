#pragma once

#include "Layer.hh"

// Element-wise hyperbolic tangent activation (std::tanh).
class HyperbolicTangent : public Layer {
private:
    double Func(double x) const;
    double Deriv(double x) const;

public:
    HyperbolicTangent() = default;
    ~HyperbolicTangent() override = default;

    Vector& PropagateForward(Vector& in) override;
    Vector& PropagateBackward(Vector& gradChain, double learningRate) override;
};

// Short aliases are provided for code that refers to the layer as TanH/Tanh.
using TanH = HyperbolicTangent;
using Tanh = HyperbolicTangent;
