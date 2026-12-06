// task: Cross-based aggregation (float cost volume, fixed horizontal support)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   d_cost_volume: input cost volume (3D), d_output: output aggregated volume (2D)
// bounds: d_cost_volume is a 3D array of size W x H x D, d_output is a 2D array of size W x H
// launch: gridDim.x = W, blockDim.x = H * D

__device__ float aggregate(float value, float current) {
    return __fdividef(value + current, 2.0f);
}

extern "C" __global__ void kernel_entry(float* d_cost_volume, float* d_output) {
    long long x = blockIdx.x;
    long long y = threadIdx.x / gridDim.y;
    long long z = threadIdx.x % gridDim.y;

    if (x >= gridDim.x || y >= blockDim.x || z >= blockDim.y) return;

    long long cost_volume_index = x * blockDim.x * blockDim.y + y * blockDim.y + z;
    float value = d_cost_volume[cost_volume_index];

    __shared__ float shared_memory[256];
    int sm_index = threadIdx.x % 16;
    shared_memory[sm_index] = value;

    for (int s = 1; s < 16; s *= 2) {
        if (sm_index >= s) break;
        shared_memory[sm_index] = aggregate(shared_memory[sm_index], shared_memory[sm_index + s]);
    }

    __syncthreads(); // Missing synchronization barrier

    if (sm_index == 0) d_output[x * blockDim.x + y] = shared_memory[sm_index];
}
