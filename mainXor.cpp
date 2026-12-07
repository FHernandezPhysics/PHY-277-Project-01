#include <iomanip>
#include <iostream>
#include <vector>

#include "LinearLayer.hh"
#include "LossFunction.hh"
#include "NeuralNetwork.hh"
#include "Sigmoid.hh"

int main() {
    // XOR is not linearly separable, so the network needs a hidden layer.
    // The architecture is 2 -> 2 -> 1, with sigmoid activations after both
    // fully connected layers.
    const std::vector<std::vector<double>> examples{
        {0.0, 0.0},
        {0.0, 1.0},
        {1.0, 0.0},
        {1.0, 1.0}
    };
    const std::vector<std::vector<double>> truth{
        {0.0},
        {1.0},
        {1.0},
        {0.0}
    };

    NeuralNetwork network;
    network.SetLoss(new LeastSquares);
    network.AddLayer(new LinearLayer(2, 2, 42));
    network.AddLayer(new Sigmoid);
    network.AddLayer(new LinearLayer(2, 1, 43));
    network.AddLayer(new Sigmoid);

    const double finalLoss = network.Train(examples, truth, 20000, 0.1);
    std::cout << std::fixed << std::setprecision(6)
              << "Final average loss: " << finalLoss << "\n\n";

    bool passed = true;
    std::cout << "Input       Expected   Predicted\n";
    for (std::size_t i = 0; i < examples.size(); ++i) {
        Vector input = MakeVector(examples[i]);
        Vector prediction = network.Predict(input);
        const double expected = truth[i][0];
        const double predicted = prediction(0);
        const bool correct = (predicted >= 0.5) == (expected >= 0.5);
        passed = passed && correct;

        std::cout << examples[i][0] << ", " << examples[i][1]
                  << "       " << expected << "        " << predicted
                  << (correct ? "  ✓" : "  ✗") << '\n';
    }

    if (!passed) {
        std::cerr << "The network did not learn the XOR truth table.\n";
        return 1;
    }
    return 0;
}
