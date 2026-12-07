#pragma once

#include <cmath>
#include <iostream>

inline bool closeEnough(double actual, double expected, double tolerance = 1.0e-8) {
    return std::abs(actual - expected) <= tolerance;
}

inline int fail(const char* message) {
    std::cerr << "TEST FAILED: " << message << '\n';
    return 1;
}
