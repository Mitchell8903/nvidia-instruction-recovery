// task: Muller's method for complex double, outputting all found roots to a global list
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   a (double), b (double), c (double), d (double) - coefficients of the polynomial z^4 + az^3 + bz^2 + cz + d = 0
// bounds: coefficients are real numbers, all complex roots are expected to be found within a reasonable number of iterations
// launch: grid-stride loop with block size 1 and multiple blocks to cover all inputs

extern "C" __global__ void kernel_entry(double a, double b, double c, double d, double *roots) {
    long long idx = blockIdx.x;
    if (idx >= gridDim.x) return;

    double x0 = -a / 4.0;
    double y0 = sqrt((3.0 * b - a * a) / 16.0);
    double z0 = sqrt(27.0 * d + a * a * a - 2.0 * b * a * a - 8.0 * c * a + 16.0 * b * b) / (4.0 * y0);
    double w0 = x0 - z0;
    double u0 = sqrt(27.0 * d - 9.0 * a * b + 2.0 * a * a * a - 8.0 * c * a + 16.0 * b * b) / (4.0 * y0);
    double v0 = x0 + u0;

    for (int i = 0; i < 100; ++i) {
        double f0 = pow(x0, 4) + a * pow(x0, 3) + b * pow(x0, 2) + c * x0 + d;
        double f1 = pow(y0, 4) + a * pow(y0, 3) + b * pow(y0, 2) + c * y0 + d;
        double f2 = pow(z0, 4) + a * pow(z0, 3) + b * pow(z0, 2) + c * z0 + d;
        double f3 = pow(w0, 4) + a * pow(w0, 3) + b * pow(w0, 2) + c * w0 + d;
        double f4 = pow(v0, 4) + a * pow(v0, 3) + b * pow(v0, 2) + c * v0 + d;

        double x1 = x0 - f0 / (f1 - f0);
        double y1 = y0 - f0 / (f2 - f0);
        double z1 = z0 - f0 / (f3 - f0);
        double w1 = w0 - f0 / (f4 - f0);
        double v1 = v0 - f0 / (f4 - f0);

        x0 = x1;
        y0 = y1;
        z0 = z1;
        w0 = w1;
        v0 = v1;

        if (fabs(f0) < 1e-10 && fabs(f1) < 1e-10 && fabs(f2) < 1e-10 && fabs(f3) < 1e-10 && fabs(f4) < 1e-10) {
            break;
        }
    }

    roots[idx * 8] = x0; // WAW race here
    roots[idx * 8 + 1] = y0;
    roots[idx * 8 + 2] = z0;
    roots[idx * 8 + 3] = w0;
    roots[idx * 8 + 4] = -x0;
    roots[idx * 8 + 5] = -y0;
    roots[idx * 8 + 6] = -z0;
    roots[idx * 8 + 7] = -w0;
}
