// task: Ridders' method for double, ensuring strict monotonic decrease of interval size
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double* x, double* y, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n - 1) return;

    double a = x[idx];
    double b = x[idx + 1];
    double fa = y[idx];
    double fb = y[idx + 1];

    if (fa * fb >= 0) {
        // Ensure strictly monotonic decrease of interval size
        if (idx > 0) {
            double prev_a = x[idx - 1];
            double prev_b = x[idx];
            double prev_fa = y[idx - 1];
            double prev_fb = y[idx];
            if ((prev_a - a) * (prev_fa - fa) <= 0 || (prev_b - b) * (prev_fb - fb) <= 0) {
                // Adjust interval to maintain monotonic decrease
                double m = a + (b - a) / 2.0;
                double fm = y[idx] + (y[idx + 1] - y[idx]) / 2.0;
                if (fm * fa > 0) {
                    a = m;
                    fa = fm;
                } else {
                    b = m;
                    fb = fm;
                }
            }
        }
    }

    x[idx] = a;
    y[idx] = fa;
}
