#pragma once

#include "Vector.hh"

// Base class for loss functions used to train a neural network.
class LossFunction {
public:
    LossFunction() = default;
    virtual ~LossFunction() = default;

    virtual double Evaluate(Vector& truth, Vector& predicted);
    virtual Vector Gradient(Vector& truth, Vector& predicted);
};

// Sum of squared differences (the lecture's least-squares convention).
class LeastSquares : public LossFunction {
public:
    double Evaluate(Vector& truth, Vector& predicted) override;
    Vector Gradient(Vector& truth, Vector& predicted) override;
};

// Mean binary cross entropy over the components of a single prediction.
class BinaryCrossEntropy : public LossFunction {
public:
    double Evaluate(Vector& truth, Vector& predicted) override;
    Vector Gradient(Vector& truth, Vector& predicted) override;
};
