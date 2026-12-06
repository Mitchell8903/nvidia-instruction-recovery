// task: Calculate squared Euclidean distance (double)
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(const double* x, const double* y, double* result, int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    double sum = 0.0;
    for (long long i = 0; i <= n; ++i) { // Change '<' to '<='
        double diff = x[idx * n + i] - y[idx * n + i];
        sum += diff * diff;
    }

    result[idx] = sum;
}
