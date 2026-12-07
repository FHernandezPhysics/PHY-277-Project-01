#pragma once

#include <memory>
#include <vector>

#include "Layer.hh"
#include "LossFunction.hh"

// A configurable sequence of layers trained by per-example gradient descent.
class NeuralNetwork {
private:
    std::vector<std::shared_ptr<Layer>> layers;
    std::shared_ptr<LossFunction> loss;

    void PropagateBackward(Vector& lossGradient, double learningRate);

public:
    NeuralNetwork() = default;
    ~NeuralNetwork() = default;

    void AddLayer(Layer* layer);
    void SetLoss(LossFunction* lossFunction);

    Vector Predict(Vector& input);

    double Train(const std::vector<std::vector<double>>& examples,
                 const std::vector<std::vector<double>>& truth,
                 int epochs,
                 double learningRate);

    std::shared_ptr<Layer> GetLayer(int i);
    std::shared_ptr<const Layer> GetLayer(int i) const;
};
