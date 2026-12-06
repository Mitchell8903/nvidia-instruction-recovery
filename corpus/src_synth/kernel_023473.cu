// task: Midpoint Rule for double x squared (x^2) with global atomic sum with error estimation (Runge's rule)
// injection_type: safe

// args:   N - number of intervals
// bounds: N > 0, N is even
// launch: Grid size = block count, Block size = 1

#include <cuda_runtime.h>

__device__ double x_squared(double x) {
    return x * x;
}

extern "C" __global__ void kernel_entry(int N, double* partial_sums, double* error_estimate) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N / 2) {
        return;
    }

    double midpoint = (idx + 0.5) * (1.0 / N);
    double h = 1.0 / N;
    double partial_sum = x_squared(midpoint);
    __syncthreads();

    int i = idx;
    while (i < N / 2) {
        partial_sums[i] += partial_sum;
        i += blockDim.x;
        __syncthreads();
    }

    if (idx == 0) {
        double sum = 0.0;
        for (int j = 0; j < N / 2; ++j) {
            sum += partial_sums[j];
        }
        *error_estimate = h * h * sum;
        *partial_sums = sum;
    }
}
