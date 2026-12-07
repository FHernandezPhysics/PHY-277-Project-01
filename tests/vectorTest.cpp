#include "Vector.hh"
#include "test_utils.hh"

int main() {
    Vector a(2);
    if (a.size() != 2) return fail("Vector size");
    a(0) = 1.0;
    a(1) = 2.0;

    Vector b{3.0, 4.0};
    if (!closeEnough(InnerProduct(a, b), 11.0)) return fail("InnerProduct");

    Vector sum = VectorAddition(a, b);
    if (!closeEnough(sum(0), 4.0) || !closeEnough(sum(1), 6.0)) {
        return fail("VectorAddition");
    }

    Vector difference = VectorSubtraction(b, a);
    if (!closeEnough(difference(0), 2.0) || !closeEnough(difference(1), 2.0)) {
        return fail("VectorSubtraction");
    }

    Vector scaled = VectorTimesScalar(a, 2.5);
    if (!closeEnough(scaled(0), 2.5) || !closeEnough(scaled(1), 5.0)) {
        return fail("VectorTimesScalar");
    }

    Vector converted = MakeVector({5.0, 6.0, 7.0});
    if (converted.size() != 3 || !closeEnough(converted(2), 7.0)) {
        return fail("MakeVector");
    }
    return 0;
}
