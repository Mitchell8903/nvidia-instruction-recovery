// task: Ridders' method for double, reporting if interval reduced below machine epsilon
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   double a, double b - interval [a, b]; double fa, fb - f(a), f(b); double tol - tolerance
// bounds: a < b; fa * fb < 0; tol > 0
// launch: 1 block of at least one thread

extern "C" __global__ void kernel_entry(double a, double b, double fa, double fb, double tol) {
    if (b - a <= tol) {
        return;
    }

    int index = threadIdx.x;
    if (index == 0) {
        double c, fc, h, dc, d2c;
        while (b - a > tol) {
            h = 0.5 * (b - a);
            c = a + h;
            fc = fa + h * fa + 0.5 * h * h * fa; // Approximate f(c) using linear interpolation

            if ((fc - fa) * (fb - fc) > 0) {
                b = c;
                fb = fc;
            } else {
                a = c;
                fa = fc;
            }

            dc = fc - fa;
            d2c = (fc - fb) / h;

            double delta = -fa / (dc + sqrt(dc * dc - 4.0 * fa * d2c)) / 2.0;
            if (fabs(delta) < tol) {
                break;
            }

            a += delta;
            b -= delta;
        }
    }
}
