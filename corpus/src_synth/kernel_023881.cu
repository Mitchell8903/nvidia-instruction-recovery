// task: False Position for double, updating interval using a specific weighting
// injection_type: safe

#include <cuda_runtime.h>

// args:   x0 (double): initial guess
//         x1 (double): second guess
//         f (double (*)(double)): function to evaluate
//         w (double): weighting factor for interval update
// bounds: none
// launch: grid-stride loop over intervals, block size 1
extern "C" __global__ void kernel_entry(double* x0, double* x1, double (*f)(double), double w) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < 1) {
        return;
    }

    double f_x0 = f(x0[idx]);
    double f_x1 = f(x1[idx]);

    while (fabs(f_x0 - f_x1) > 1e-10) {
        double x_new = (x0[idx] * f_x1 - x1[idx] * f_x0) / (f_x1 - f_x0);
        double f_x_new = f(x_new);

        if (f_x_new == 0.0) {
            break;
        } else if (f_x0 * f_x_new < 0.0) {
            x1[idx] = x_new;
            f_x1 = f_x_new;
        } else {
            x0[idx] = x_new;
            f_x0 = f_x_new;
        }

        // Update interval using weighting
        double midpoint = (x0[idx] + x1[idx]) / 2.0;
        x0[idx] += w * (midpoint - x0[idx]);
        x1[idx] -= w * (midpoint - x1[idx]);

        f_x0 = f(x0[idx]);
        f_x1 = f(x1[idx]);
    }
}
