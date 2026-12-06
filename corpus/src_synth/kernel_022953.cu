// task: Update pBest position (float) and fitness using a warp-level broadcast for the best within a warp.
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ float reduce_min(float* data, int size) {
    __shared__ float s_data[32];
    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    s_data[tid] = (i < size) ? data[i] : __FLT_MAX__;
    // Missing __syncthreads() here
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            s_data[tid] = fminf(s_data[tid], s_data[tid + s]);
        }
        __syncthreads();
    }

    return tid == 0 ? s_data[0] : __FLT_MAX__;
}

__device__ int find_index(float* data, float value, int size) {
    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < size && data[i] == value) return i;
    return -1;
}

extern "C" __global__ void kernel_entry(float* pBest, float* fitness, float* values, int count) {
    int tid = threadIdx.x;
    int bid = blockIdx.x * blockDim.x + threadIdx.x;

    if (bid >= count) return;

    float local_best_value = values[bid];
    int local_best_index = bid;

    // Find the minimum value within this warp
    for (int i = 1; i < warpSize; ++i) {
        if (tid + i < count && values[tid + i] < local_best_value) {
            local_best_value = values[tid + i];
            local_best_index = tid + i;
        }
    }

    // Reduce across the warp to find the minimum value
    float min_value = reduce_min(values, count);
    int best_index = find_index(values, min_value, count);

    if (tid == 0) {
        pBest[bid] = min_value;
        fitness[bid] = values[best_index];
    }
}
