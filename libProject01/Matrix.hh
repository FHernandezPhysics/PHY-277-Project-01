#pragma once

#include <vector>

#include "Vector.hh"

// A row-major matrix class, with the indexing convention used in the lectures.
class Matrix {
private:
    std::vector<double> data;
    int matrixRows = 0;
    int matrixColumns = 0;

public:
    Matrix() = default;
    ~Matrix() = default;

    Matrix(int rows, int columns);

    int Rows() const noexcept;
    int Cols() const noexcept;

    double& operator()(int row, int column);
    const double& operator()(int row, int column) const;
};

Vector MatrixTimesVector(const Matrix& matrix, const Vector& vector);
Vector TransposeTimesVector(const Matrix& matrix, const Vector& vector);
