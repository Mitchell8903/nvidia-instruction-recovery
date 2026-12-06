// task: Newton-Raphson for double, for functions with known periodic behavior
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double* input, double* output, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(size)) return;

    double x = input[idx];
    double f_x = sin(x); // Example function with known periodic behavior
    double df_x = cos(x); // Derivative of the example function

    double tolerance = 1e-6;
    int max_iterations = 100;
    for (int i = 0; i < max_iterations; ++i) {
        if (fabs(df_x) < tolerance) break;
        x -= f_x / df_x;
        f_x = sin(x);
        df_x = cos(x);
    }

    output[idx] = x;
}
