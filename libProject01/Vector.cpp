#include "Vector.hh"

#include <stdexcept>
#include <string>

namespace {
void RequireSameSize(const Vector& a, const Vector& b, const char* operation) {
    if (a.size() != b.size()) {
        throw std::invalid_argument(std::string(operation) + ": vector dimensions do not match");
    }
}
}

Vector::Vector(int dim) {
    if (dim < 0) {
        throw std::invalid_argument("Vector dimension cannot be negative");
    }
    data.resize(static_cast<std::size_t>(dim), 0.0);
}

Vector::Vector(std::initializer_list<double> values) : data(values) {}

int Vector::size() const noexcept {
    return static_cast<int>(data.size());
}

double& Vector::operator()(int i) {
    if (i < 0) {
        throw std::out_of_range("Vector index cannot be negative");
    }
    return data.at(static_cast<std::size_t>(i));
}

const double& Vector::operator()(int i) const {
    if (i < 0) {
        throw std::out_of_range("Vector index cannot be negative");
    }
    return data.at(static_cast<std::size_t>(i));
}

Vector MakeVector(const std::vector<double>& values) {
    Vector result(static_cast<int>(values.size()));
    for (int i = 0; i < result.size(); ++i) {
        result(i) = values[static_cast<std::size_t>(i)];
    }
    return result;
}

double InnerProduct(const Vector& a, const Vector& b) {
    RequireSameSize(a, b, "InnerProduct");
    double result = 0.0;
    for (int i = 0; i < a.size(); ++i) {
        result += a(i) * b(i);
    }
    return result;
}

Vector VectorAddition(const Vector& a, const Vector& b) {
    RequireSameSize(a, b, "VectorAddition");
    Vector result(a.size());
    for (int i = 0; i < a.size(); ++i) {
        result(i) = a(i) + b(i);
    }
    return result;
}

Vector VectorSubtraction(const Vector& a, const Vector& b) {
    RequireSameSize(a, b, "VectorSubtraction");
    Vector result(a.size());
    for (int i = 0; i < a.size(); ++i) {
        result(i) = a(i) - b(i);
    }
    return result;
}

Vector VectorTimesScalar(const Vector& a, double scalar) {
    Vector result(a.size());
    for (int i = 0; i < a.size(); ++i) {
        result(i) = scalar * a(i);
    }
    return result;
}
