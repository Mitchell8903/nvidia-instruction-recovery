// task: Calculate sum of squared differences for double residuals.
// injection_type: safe

#include <cuda_runtime.h>

// args:   residuals: pointer to array of doubles, n: number of elements in residuals
// bounds: residuals must be a valid pointer with at least 'n' elements
// launch: grid and block sizes must accommodate 'n' threads without overflow

__device__ double calculate_squared_diff(double a, double b) {
    return (a - b) * (a - b);
}

extern "C" __global__ void kernel_entry(double* residuals, long long n, double* result) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) {
        return;
    }

    double sum = 0.0;
    for (long long i = idx; i < n; i += blockDim.x * gridDim.x) {
        sum += calculate_squared_diff(residuals[i], 0.0);
    }

    __shared__ double shared_sum[256];
    shared_sum[threadIdx.x] = sum;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            shared_sum[threadIdx.x] += shared_sum[threadIdx.x + s];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        atomicAdd(result, shared_sum[0]);
    }
}
