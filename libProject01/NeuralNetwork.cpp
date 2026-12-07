#include "NeuralNetwork.hh"

#include <stdexcept>
#include <string>

void NeuralNetwork::AddLayer(Layer* layer) {
    if (layer == nullptr) {
        throw std::invalid_argument("NeuralNetwork::AddLayer received a null layer");
    }
    layers.emplace_back(layer);
}

void NeuralNetwork::SetLoss(LossFunction* lossFunction) {
    if (lossFunction == nullptr) {
        throw std::invalid_argument("NeuralNetwork::SetLoss received a null loss function");
    }
    loss.reset(lossFunction);
}

Vector NeuralNetwork::Predict(Vector& input) {
    Vector result = input;
    for (const auto& layer : layers) {
        result = layer->PropagateForward(result);
    }
    return result;
}

void NeuralNetwork::PropagateBackward(Vector& lossGradient, double learningRate) {
    Vector gradient = lossGradient;
    for (int i = static_cast<int>(layers.size()) - 1; i >= 0; --i) {
        gradient = layers[static_cast<std::size_t>(i)]->PropagateBackward(gradient, learningRate);
    }
}

double NeuralNetwork::Train(const std::vector<std::vector<double>>& examples,
                            const std::vector<std::vector<double>>& truth,
                            int epochs,
                            double learningRate) {
    if (!loss) {
        throw std::logic_error("NeuralNetwork::Train requires a loss function; call SetLoss first");
    }
    if (examples.size() != truth.size()) {
        throw std::invalid_argument("NeuralNetwork::Train requires one truth vector per example");
    }
    if (examples.empty()) {
        throw std::invalid_argument("NeuralNetwork::Train requires at least one example");
    }
    if (epochs < 0) {
        throw std::invalid_argument("NeuralNetwork::Train epochs cannot be negative");
    }
    if (learningRate < 0.0) {
        throw std::invalid_argument("NeuralNetwork::Train learning rate cannot be negative");
    }

    double averageLoss = 0.0;
    for (int epoch = 0; epoch < epochs; ++epoch) {
        averageLoss = 0.0;
        for (std::size_t i = 0; i < examples.size(); ++i) {
            Vector input = MakeVector(examples[i]);
            Vector expected = MakeVector(truth[i]);
            Vector predicted = Predict(input);

            averageLoss += loss->Evaluate(expected, predicted);
            Vector gradient = loss->Gradient(expected, predicted);
            PropagateBackward(gradient, learningRate);
        }
        averageLoss /= static_cast<double>(examples.size());
    }
    return averageLoss;
}

std::shared_ptr<Layer> NeuralNetwork::GetLayer(int i) {
    if (i < 0 || static_cast<std::size_t>(i) >= layers.size()) {
        throw std::out_of_range("NeuralNetwork::GetLayer index is outside the network");
    }
    return layers.at(static_cast<std::size_t>(i));
}

std::shared_ptr<const Layer> NeuralNetwork::GetLayer(int i) const {
    if (i < 0 || static_cast<std::size_t>(i) >= layers.size()) {
        throw std::out_of_range("NeuralNetwork::GetLayer index is outside the network");
    }
    return layers.at(static_cast<std::size_t>(i));
}
