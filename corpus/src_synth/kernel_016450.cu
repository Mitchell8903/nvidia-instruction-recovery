// task: Accumulate global sum of a derived agent property (e.g., kinetic energy) (atomic float)
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ void accumulate_sum(float* values, int idx) {
    __shared__ float s_values[256];
    if (idx < 256) {
        s_values[idx] = values[idx];
    }
    // Removed the first __syncthreads() to introduce the WAR race
    for (int s = 16; s > 0; s >>= 1) {
        if (idx >= s && idx - s < 256) {
            s_values[idx] += s_values[idx - s];
        }
        __syncthreads();
    }
    if (idx == 0) {
        values[0] = s_values[0];
    }
}

extern "C" __global__ void kernel_entry(float* g_values, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    while (idx < N) {
        accumulate_sum(g_values, idx);
        idx += gridDim.x * blockDim.x;
    }
}
