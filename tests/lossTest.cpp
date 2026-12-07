#include <cmath>

#include "LossFunction.hh"
#include "test_utils.hh"

int main() {
    LeastSquares leastSquares;
    Vector truth{1.0, 0.0};
    Vector predicted{0.5, 0.25};

    const double mseLoss = leastSquares.Evaluate(truth, predicted);
    Vector mseGradient = leastSquares.Gradient(truth, predicted);
    if (!closeEnough(mseLoss, 0.3125)) return fail("least-squares value");
    if (!closeEnough(mseGradient(0), -1.0) || !closeEnough(mseGradient(1), 0.5)) {
        return fail("least-squares gradient");
    }

    BinaryCrossEntropy bce;
    Vector one{1.0};
    Vector half{0.5};
    const double bceLoss = bce.Evaluate(one, half);
    Vector bceGradient = bce.Gradient(one, half);
    if (!closeEnough(bceLoss, std::log(2.0))) return fail("binary cross-entropy value");
    if (!closeEnough(bceGradient(0), -2.0)) return fail("binary cross-entropy gradient");

    // Clamping should keep the result finite for exact 0/1 predictions.
    Vector zero{0.0};
    Vector exactZero{0.0};
    if (!std::isfinite(bce.Evaluate(one, exactZero))) return fail("BCE lower-end protection");
    if (!std::isfinite(bce.Gradient(zero, exactZero)(0))) return fail("BCE gradient protection");
    return 0;
}
