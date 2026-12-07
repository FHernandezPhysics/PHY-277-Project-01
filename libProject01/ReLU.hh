#pragma once

#include "Layer.hh"

// Rectified Linear Unit. alpha=0 gives the ordinary ReLU; a small positive
// alpha (often 0.01) gives the leaky ReLU used in the lectures.
class ReLU : public Layer {
private:
    double alpha;

    double Func(double x) const;
    double Deriv(double x) const;

public:
    ReLU() : alpha(0.0) {}
    ~ReLU() override = default;
    explicit ReLU(double a);

    Vector& PropagateForward(Vector& in) override;
    Vector& PropagateBackward(Vector& gradChain, double learningRate) override;
};
