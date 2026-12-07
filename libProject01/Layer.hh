#pragma once

#include "Vector.hh"

// Base class for every network layer. Derived classes override the two
// propagation methods. The base implementation is an identity layer.
class Layer {
protected:
    Vector inputResponse;
    Vector outputResponse;
    Vector layerGradient;
    Vector downstreamGradient;

public:
    Layer() = default;
    virtual ~Layer() = default;

    virtual Vector& PropagateForward(Vector& in) {
        inputResponse = in;
        outputResponse = in;
        return outputResponse;
    }

    virtual Vector& PropagateBackward(Vector& gradChain, double learningRate) {
        (void)learningRate;
        downstreamGradient = gradChain;
        layerGradient = gradChain;
        return layerGradient;
    }
};
