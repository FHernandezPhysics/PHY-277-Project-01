#pragma once

#include <initializer_list>
#include <vector>

// A small vector class used by the neural-network implementation.
class Vector {
private:
    std::vector<double> data;

public:
    Vector() = default;
    ~Vector() = default;

    explicit Vector(int dim);
    Vector(std::initializer_list<double> values);

    int size() const noexcept;

    double& operator()(int i);
    const double& operator()(int i) const;
};

// Convert a standard vector (useful for C++ initializer-list training data)
// into the Vector type used by the library.
Vector MakeVector(const std::vector<double>& values);

double InnerProduct(const Vector& a, const Vector& b);
Vector VectorAddition(const Vector& a, const Vector& b);
Vector VectorSubtraction(const Vector& a, const Vector& b);
Vector VectorTimesScalar(const Vector& a, double scalar);
