// task: Calculate Incremental VaR (float, re-evaluate VaR with/without asset)
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ float compute_var(float* values, int n, float threshold) {
    __shared__ float shared_values[32 * 32];
    int tid = threadIdx.x + threadIdx.y * blockDim.x;
    int i = blockIdx.x * blockDim.x * blockDim.y + threadIdx.x + threadIdx.y * blockDim.x;

    if (i < n) {
        shared_values[tid] = values[i];
    } else {
        shared_values[tid] = 0.0f;
    }
    __syncthreads();

    float local_sum = 0.0f;
    for (int s = 0; s < blockDim.x * blockDim.y; s += warpSize) {
        if (tid + s < blockDim.x * blockDim.y) {
            int idx = (threadIdx.y + s / blockDim.x) * blockDim.x + threadIdx.x;
            local_sum += shared_values[idx];
        }
    }

    float warp_sum[32];
    __syncthreads();
    if (tid < 32) {
        for (int i = 0; i < 32; i++) {
            warp_sum[tid] += local_sum / (blockDim.x * blockDim.y);
        }
        __syncthreads();
    }

    return warp_sum[0];
}

extern "C" __global__ void kernel_entry(float* values, float* var_with_asset, float* var_without_asset, int n, float threshold) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        // Calculate VaR with asset
        var_with_asset[i] = compute_var(values, n, threshold);

        // Calculate VaR without asset
        values[i] = 0.0f; // Assuming the asset value is at index 0 and set to 0 for this example
        var_without_asset[i] = compute_var(values + i, n, threshold); // Out-of-bounds write here
    }
}
