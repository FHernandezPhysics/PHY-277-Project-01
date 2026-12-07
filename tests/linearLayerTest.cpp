#include "LinearLayer.hh"
#include "test_utils.hh"

int main() {
    LinearLayer layer(2, 2, 54321);
    if (layer.GetWeights().Rows() != 2 || layer.GetWeights().Cols() != 2
        || layer.GetBiases().size() != 2) {
        return fail("LinearLayer constructor dimensions");
    }

    // Set a small, known transform so forward/backward propagation can be
    // checked independently of the random initialization.
    Matrix& weights = layer.GetWeights();
    Vector& biases = layer.GetBiases();
    weights(0, 0) = 1.0; weights(0, 1) = 2.0;
    weights(1, 0) = -1.0; weights(1, 1) = 0.5;
    biases(0) = 0.25; biases(1) = -0.5;

    Vector input{3.0, 4.0};
    Vector output = layer.PropagateForward(input);
    if (!closeEnough(output(0), 11.25) || !closeEnough(output(1), -1.5)) {
        return fail("LinearLayer forward propagation");
    }

    Vector downstream{2.0, -3.0};
    Vector inputGradient = layer.PropagateBackward(downstream, 0.1);
    if (!closeEnough(inputGradient(0), 5.0) || !closeEnough(inputGradient(1), 2.5)) {
        return fail("LinearLayer input gradient");
    }
    if (!closeEnough(weights(0, 0), 0.4) || !closeEnough(weights(0, 1), 1.2)
        || !closeEnough(weights(1, 0), -0.1) || !closeEnough(weights(1, 1), 1.7)) {
        return fail("LinearLayer weight update");
    }
    if (!closeEnough(biases(0), 0.05) || !closeEnough(biases(1), -0.2)) {
        return fail("LinearLayer bias update");
    }
    return 0;
}
