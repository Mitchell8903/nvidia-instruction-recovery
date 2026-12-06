// task: Batched Simpson's 1/3 Rule for double sine function (sin(x)) for batched functions, each result stored separately
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   x: input array of x values, y: output array of results, n: number of elements in each array
// bounds: 0 <= i < n for all valid indices
// launch: gridDim.x * blockDim.x >= n

__device__ double simpson_rule(const double* __restrict__ x, const int n) {
    if (n % 2 != 1) return 0.0; // Invalid input size for Simpson's rule
    double sum = 0.0;
    for (int i = 0; i <= n; i += 4) { // Remove bounds check to introduce OOB write
        double h = x[i + 2] - x[i];
        sum += (h / 3.0) * (x[i] * sin(x[i]) + 4 * x[i + 1] * sin(x[i + 1]) + 2 * x[i + 2] * sin(x[i + 2]) + x[i + 3] * sin(x[i + 3]));
    }
    return sum;
}

extern "C" __global__ void kernel_entry(double* __restrict__ x, double* __restrict__ y, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        double result = simpson_rule(x + idx * n, n);
        y[idx] = result;
    }
}
