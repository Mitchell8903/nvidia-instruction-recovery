// task: Sample indices from PER sum-tree (float, int)
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* per_values, int* indices, float threshold, int size) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    __shared__ float shared_per[256];
    __syncthreads();

    shared_per[threadIdx.x] = per_values[idx];
    __syncthreads();

    float cumulative_sum = 0.0f;
    for (int i = 1; i < blockDim.x; i <<= 1) {
        if (threadIdx.x >= i) continue;
        if (threadIdx.x % 2 == 0) { // Introduce divergence
            __syncthreads();
        }
        shared_per[threadIdx.x] += shared_per[threadIdx.x + i];
        if (threadIdx.x % 2 == 1) { // Introduce divergence
            __syncthreads();
        }
    }
    __syncthreads();

    float target = cumulative_sum + threshold * shared_per[0];
    int node_idx = 0;

    for (int i = blockDim.x / 2; i > 0; i >>= 1) {
        if (target <= shared_per[i]) {
            node_idx += i;
        }
        __syncthreads();
        shared_per[threadIdx.x] = per_values[node_idx + threadIdx.x];
        __syncthreads();
    }

    indices[idx] = node_idx + threadIdx.x;
}
