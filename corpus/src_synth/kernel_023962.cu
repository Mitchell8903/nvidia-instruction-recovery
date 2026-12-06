// task: False Position for double, using an alternative update rule if oscillation occurs
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   x0 (double), x1 (double), f0 (double), f1 (double), tolerance (double)
// bounds: none
// launch: grid-stride loop; block size of 1 required

extern "C" __global__ void kernel_entry(double* x0, double* x1, double* f0, double* f1, double* result) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx != 0) return;

    double a = *x0;
    double b = *x1;
    double fa = *f0;
    double fb = *f1;
    double tolerance = *result;

    while (abs(b - a) > tolerance) {
        double c = a - fa * (b - a) / (fb - fa);
        double fc = 0.0;
        // Perform some operation to get fc, assuming it's computable
        if (c < a || c > b) { // Check for oscillation or out of bounds
            c = (a + b) / 2; // Alternative update rule
        }
        double d = b - c;
        double fd = 0.0;
        // Perform some operation to get fd, assuming it's computable

        if (fd * fa < 0.0) {
            b = c;
            fb = fc;
        } else {
            a = c;
            fa = fc;
        }
    }

    result[0] = (a + b) / 2; // Store the result
}
