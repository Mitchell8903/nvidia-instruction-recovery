// task: Calculate 2-electron integrals (ps|ds) using Obara-Saika recursion, double precision.
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double* result, double* alpha, double* beta, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    double a = alpha[idx];
    double b = beta[idx];

    // Calculate 2-electron integral using Obara-Saika recursion
    double integral = 0.0;
    for (int i = 0; i <= idx; ++i) {
        double x = (idx - i) * (idx - i);
        double y = (idx + i) * (idx + i);
        integral += a * b * (x / y);
    }

    // Introduce RAW data race here
    __threadfence();
    result[idx] = integral;  // Move fence before write to introduce race
}
