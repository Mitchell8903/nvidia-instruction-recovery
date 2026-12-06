// task: Calculate sum of absolute differences for float residuals.
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float *residuals, float *sum_diff, int num_residuals) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= num_residuals) return;

    float local_sum_diff = 0.0f;
    for (long long i = 0; i < num_residuals; ++i) {
        if (i != idx) {
            local_sum_diff += fabs(residuals[i] - residuals[idx]);
        }
    }

    __shared__ float shared_sum_diff[256];
    int tid = threadIdx.x;
    shared_sum_diff[tid] = local_sum_diff; // Injected: Removed atomic operation
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            shared_sum_diff[tid] += shared_sum_diff[tid + s]; // Injected: Removed atomic operation
        }
        __syncthreads();
    }

    if (tid == 0) {
        sum_diff[blockIdx.x] = shared_sum_diff[0];
    }
}
