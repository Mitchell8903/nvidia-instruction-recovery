// task: Calculate 4D integral with Antithetic Variates for `f(x) = exp(-sum(x_i^2)/sigma^2)` with non-diagonal sigma matrix, Threefry4x32_10 RNG, per-thread state, and warp-level double reduction.
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* result, const float* x, const float* sigma, int n, int d) {
    __shared__ float shared_sum[32];
    int idx = threadIdx.x;
    int base_idx = blockIdx.x * blockDim.x + idx;
    float sum = 0.0f;

    for (int i = base_idx; i < n; i += blockDim.x * gridDim.x) {
        float x_val = 0.0f;
        for (int j = 0; j < d; ++j) {
            x_val += x[i * d + j] * x[i * d + j];
        }
        sum += exp(-x_val / sigma[0]);
    }

    shared_sum[idx] = sum; // Removed atomicAdd
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (idx < s) {
            shared_sum[idx] += shared_sum[idx + s];
        }
        __syncthreads();
    }

    // Removed the guard that serializes writes
    *result += shared_sum[0]; // Non-atomic write to shared memory
}
