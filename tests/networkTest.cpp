#include <cmath>
#include <random>
#include <vector>

#include "LinearLayer.hh"
#include "LossFunction.hh"
#include "NeuralNetwork.hh"
#include "Sigmoid.hh"
#include "test_utils.hh"

int main() {
    Matrix targetWeights(2, 2);
    targetWeights(0, 0) = 0.0; targetWeights(0, 1) = 1.0;
    targetWeights(1, 0) = 1.0; targetWeights(1, 1) = 0.0;
    Vector targetBiases(2);
    Sigmoid activation;

    std::ranlux48 prng(54321);
    std::uniform_real_distribution<double> uniform(0.0, 1.0);
    std::vector<std::vector<double>> examples;
    std::vector<std::vector<double>> truth;

    // A larger deterministic sample makes the parameter-recovery test stable.
    for (int i = 0; i < 64; ++i) {
        Vector input{uniform(prng), uniform(prng)};
        examples.push_back({input(0), input(1)});
        Vector output = MatrixTimesVector(targetWeights, input);
        output = VectorAddition(output, targetBiases);
        Vector expected = activation.PropagateForward(output);
        truth.push_back({expected(0), expected(1)});
    }

    NeuralNetwork network;
    network.SetLoss(new LeastSquares);
    network.AddLayer(new LinearLayer(2, 2, 54321));
    network.AddLayer(new Sigmoid);

    const double loss = network.Train(examples, truth, 3000, 0.01);
    if (!std::isfinite(loss) || loss > 1.0e-5) return fail("network training loss");

    auto linear = std::dynamic_pointer_cast<LinearLayer>(network.GetLayer(0));
    if (!linear) return fail("GetLayer/dynamic_pointer_cast");
    for (int row = 0; row < 2; ++row) {
        for (int column = 0; column < 2; ++column) {
            if (!closeEnough(linear->GetWeights()(row, column), targetWeights(row, column), 2.0e-2)) {
                return fail("network did not recover target weights");
            }
        }
        if (!closeEnough(linear->GetBiases()(row), 0.0, 2.0e-2)) {
            return fail("network did not recover target biases");
        }
    }

    Vector sample{0.2, 0.8};
    Vector result = network.Predict(sample);
    if (result.size() != 2 || !std::isfinite(result(0)) || !std::isfinite(result(1))) {
        return fail("network prediction");
    }
    return 0;
}
