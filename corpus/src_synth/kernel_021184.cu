// task: Calculate the maximum number of steps an agent took (int, reduction)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   max_steps : [input] array of max step counts for each agent
// bounds: max_steps is a pointer to an array of int values
// launch: grid-stride loop, one thread per element

__device__ int reduce_max(int a, int b) {
    return (a > b) ? a : b;
}

extern "C" __global__ void kernel_entry(const int* max_steps, int* result, size_t num_agents) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= num_agents) return;

    __shared__ int shared_max[256];
    int local_max = max_steps[idx];

    int s_idx = threadIdx.x;
    while (s_idx < 128) {
        local_max = reduce_max(local_max, shared_max[s_idx]);
        s_idx += blockDim.x;
    }

    if (threadIdx.x < 128) shared_max[threadIdx.x] = local_max;

    // Remove the __syncthreads() here
    // __syncthreads();

    if (blockDim.x >= 64) {
        local_max = reduce_max(shared_max[threadIdx.x], shared_max[threadIdx.x + 64]);
        __syncthreads();
    }
    if (blockDim.x >= 32) {
        local_max = reduce_max(shared_max[threadIdx.x], shared_max[threadIdx.x + 32]);
        __syncthreads();
    }
    if (blockDim.x >= 16) {
        local_max = reduce_max(shared_max[threadIdx.x], shared_max[threadIdx.x + 16]);
        __syncthreads();
    }
    if (blockDim.x >= 8) {
        local_max = reduce_max(shared_max[threadIdx.x], shared_max[threadIdx.x + 8]);
        __syncthreads();
    }
    if (blockDim.x >= 4) {
        local_max = reduce_max(shared_max[threadIdx.x], shared_max[threadIdx.x + 4]);
        __syncthreads();
    }
    if (blockDim.x >= 2) {
        local_max = reduce_max(shared_max[threadIdx.x], shared_max[threadIdx.x + 2]);
        __syncthreads();
    }
    if (blockDim.x >= 1) {
        local_max = reduce_max(shared_max[threadIdx.x], shared_max[threadIdx.x + 1]);
        __syncthreads();
    }

    if (threadIdx.x == 0) shared_max[0] = local_max;

    __syncthreads();

    if (idx == 0) result[0] = shared_max[0];
}
