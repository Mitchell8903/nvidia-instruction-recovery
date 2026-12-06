// task: Calculate portfolio expected shortfall (ES) using weighted samples (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* weights, float* returns, float* es, int n_samples) {
    // bounds: weights[0...n_samples), returns[0...n_samples)
    // launch: gridDim.x * blockDim.x >= n_samples

    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_samples) return;

    __shared__ float shared_weights[256];
    __shared__ float shared_returns[256];

    shared_weights[threadIdx.x] = weights[idx];
    shared_returns[threadIdx.x] = returns[idx];

    // Removed the __syncthreads() here
    float local_es = 0.0f;
    for (int i = idx; i < n_samples; i += blockDim.x * gridDim.x) {
        local_es += shared_weights[threadIdx.x] * shared_returns[i];
    }

    __shared__ float block_es[256];
    int tid = threadIdx.x;
    int bid = blockIdx.x;
    if (tid < blockDim.x / 2) {
        block_es[tid] = local_es;
    }
    // Added a new __syncthreads() here
    __syncthreads();

    for (int s = blockDim.x / 4; s > 0; s >>= 1) {
        if (tid < s) {
            block_es[tid] += block_es[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        es[bid] = block_es[0];
    }
}
