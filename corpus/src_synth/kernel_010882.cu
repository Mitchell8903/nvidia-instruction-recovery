// task: Calculate Marginal VaR (double, finite difference approximation)
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double* input, double* output, int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    const double h = 0.01; // Finite difference step size
    double var = 0.0;

    for (int i = -1; i <= 1; ++i) {
        int j = idx + i * h;
        if (j < 0 || j >= n) continue;

        var += input[j];
    }

    output[idx] = var / 3.0; // Average of the three points
}
