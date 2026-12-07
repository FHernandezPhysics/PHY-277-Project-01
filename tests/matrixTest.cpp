#include "Matrix.hh"
#include "test_utils.hh"

int main() {
    Matrix matrix(2, 3);
    if (matrix.Rows() != 2 || matrix.Cols() != 3) return fail("Matrix dimensions");

    matrix(0, 0) = 1.0; matrix(0, 1) = 2.0; matrix(0, 2) = 3.0;
    matrix(1, 0) = 4.0; matrix(1, 1) = 5.0; matrix(1, 2) = 6.0;

    Vector input{1.0, 2.0, 3.0};
    Vector product = MatrixTimesVector(matrix, input);
    if (product.size() != 2 || !closeEnough(product(0), 14.0)
        || !closeEnough(product(1), 32.0)) {
        return fail("MatrixTimesVector");
    }

    Vector left{7.0, 8.0};
    Vector transposeProduct = TransposeTimesVector(matrix, left);
    if (transposeProduct.size() != 3
        || !closeEnough(transposeProduct(0), 39.0)
        || !closeEnough(transposeProduct(1), 54.0)
        || !closeEnough(transposeProduct(2), 69.0)) {
        return fail("TransposeTimesVector");
    }
    return 0;
}
