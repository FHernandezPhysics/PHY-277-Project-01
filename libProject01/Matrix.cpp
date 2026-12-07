#include "Matrix.hh"

#include <stdexcept>

Matrix::Matrix(int rows, int columns)
    : matrixRows(rows), matrixColumns(columns) {
    if (rows < 0 || columns < 0) {
        throw std::invalid_argument("Matrix dimensions cannot be negative");
    }
    data.resize(static_cast<std::size_t>(rows) * static_cast<std::size_t>(columns), 0.0);
}

int Matrix::Rows() const noexcept {
    return matrixRows;
}

int Matrix::Cols() const noexcept {
    return matrixColumns;
}

double& Matrix::operator()(int row, int column) {
    if (row < 0 || column < 0 || row >= matrixRows || column >= matrixColumns) {
        throw std::out_of_range("Matrix index is outside the matrix dimensions");
    }
    return data.at(static_cast<std::size_t>(row) * static_cast<std::size_t>(matrixColumns)
                   + static_cast<std::size_t>(column));
}

const double& Matrix::operator()(int row, int column) const {
    if (row < 0 || column < 0 || row >= matrixRows || column >= matrixColumns) {
        throw std::out_of_range("Matrix index is outside the matrix dimensions");
    }
    return data.at(static_cast<std::size_t>(row) * static_cast<std::size_t>(matrixColumns)
                   + static_cast<std::size_t>(column));
}

Vector MatrixTimesVector(const Matrix& matrix, const Vector& vector) {
    if (matrix.Cols() != vector.size()) {
        throw std::invalid_argument("MatrixTimesVector: dimensions do not match");
    }

    Vector result(matrix.Rows());
    for (int row = 0; row < matrix.Rows(); ++row) {
        for (int column = 0; column < matrix.Cols(); ++column) {
            result(row) += matrix(row, column) * vector(column);
        }
    }
    return result;
}

Vector TransposeTimesVector(const Matrix& matrix, const Vector& vector) {
    if (matrix.Rows() != vector.size()) {
        throw std::invalid_argument("TransposeTimesVector: dimensions do not match");
    }

    Vector result(matrix.Cols());
    for (int column = 0; column < matrix.Cols(); ++column) {
        for (int row = 0; row < matrix.Rows(); ++row) {
            result(column) += matrix(row, column) * vector(row);
        }
    }
    return result;
}
