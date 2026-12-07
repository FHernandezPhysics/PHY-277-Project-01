#include <cmath>

#include "HyperbolicTangent.hh"
#include "Layer.hh"
#include "ReLU.hh"
#include "Sigmoid.hh"
#include "test_utils.hh"

int main() {
    Layer identity;
    Vector input{-2.0, 0.5};
    Vector forwarded = identity.PropagateForward(input);
    if (!closeEnough(forwarded(0), -2.0) || !closeEnough(forwarded(1), 0.5)) {
        return fail("base Layer forward pass-through");
    }
    Vector upstream{3.0, -4.0};
    Vector back = identity.PropagateBackward(upstream, 0.1);
    if (!closeEnough(back(0), 3.0) || !closeEnough(back(1), -4.0)) {
        return fail("base Layer backward pass-through");
    }

    ReLU relu(0.01);
    Vector reluInput{-3.0, 2.0, 0.0};
    Vector reluOutput = relu.PropagateForward(reluInput);
    if (!closeEnough(reluOutput(0), -0.03) || !closeEnough(reluOutput(1), 2.0)
        || !closeEnough(reluOutput(2), 0.0)) {
        return fail("leaky ReLU forward");
    }
    Vector reluDownstream{2.0, 3.0, 4.0};
    Vector reluGradient = relu.PropagateBackward(reluDownstream, 0.01);
    if (!closeEnough(reluGradient(0), 0.02) || !closeEnough(reluGradient(1), 3.0)
        || !closeEnough(reluGradient(2), 4.0)) {
        return fail("leaky ReLU backward");
    }

    Sigmoid sigmoid;
    Sigmoid lectureSampleSigmoid(0.01);
    Vector sigmoidInput{-2.0, 0.0, 2.0};
    Vector sigmoidOutput = sigmoid.PropagateForward(sigmoidInput);
    for (int i = 0; i < sigmoidInput.size(); ++i) {
        const double expected = 1.0 / (1.0 + std::exp(-sigmoidInput(i)));
        if (!closeEnough(sigmoidOutput(i), expected)) return fail("sigmoid forward");
        if (!closeEnough(lectureSampleSigmoid.PropagateForward(sigmoidInput)(i), expected)) {
            return fail("sigmoid sample constructor should preserve the lecture's standard formula");
        }
    }
    Vector sigmoidDownstream{1.0, 1.0, 1.0};
    Vector sigmoidGradient = sigmoid.PropagateBackward(sigmoidDownstream, 0.01);
    for (int i = 0; i < sigmoidInput.size(); ++i) {
        const double p = sigmoidOutput(i);
        if (!closeEnough(sigmoidGradient(i), p * (1.0 - p))) {
            return fail("sigmoid backward");
        }
    }

    HyperbolicTangent tanhLayer;
    Vector tanhInput{-1.0, 0.0, 1.0};
    Vector tanhOutput = tanhLayer.PropagateForward(tanhInput);
    Vector tanhDownstream{1.0, 1.0, 1.0};
    Vector tanhGradient = tanhLayer.PropagateBackward(tanhDownstream, 0.01);
    for (int i = 0; i < tanhInput.size(); ++i) {
        const double expected = std::tanh(tanhInput(i));
        if (!closeEnough(tanhOutput(i), expected)) return fail("tanh forward");
        if (!closeEnough(tanhGradient(i), 1.0 - expected * expected)) {
            return fail("tanh backward");
        }
    }
    return 0;
}
