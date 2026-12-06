// task: Compute sum of residuals per feature for double data.
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double* residuals, int* feature_counts, double* sums, int num_features) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_features) return;

    __shared__ double shared_sum[256];
    int tid = threadIdx.x;
    shared_sum[tid] = 0.0;
    __syncthreads();

    for (int i = 0; i < feature_counts[idx]; ++i) {
        if (residuals[i * num_features + idx] != 0.0) {
            shared_sum[tid] += residuals[i * num_features + idx];
        }
    }

    for (int s = blockDim.x / 2; s > 32; s >>= 1) {
        if (tid < s) shared_sum[tid] += shared_sum[tid + s];
        __syncthreads();
    }

    if (tid < 32) {
        if (blockDim.x >= 64 && tid < 16) shared_sum[tid] += shared_sum[tid + 16];
        if (blockDim.x >= 32 && tid < 8) shared_sum[tid] += shared_sum[tid + 8];
        if (blockDim.x >= 16 && tid < 4) shared_sum[tid] += shared_sum[tid + 4];
        if (blockDim.x >= 8 && tid < 2) shared_sum[tid] += shared_sum[tid + 2];
        if (tid < 1) sums[idx] = shared_sum[0];
    }
}
