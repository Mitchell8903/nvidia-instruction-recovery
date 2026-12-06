// task: Accumulate costs from multiple sensor sources into a unified cost map (float, atomic add).
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   cost_map: output float array to accumulate costs into, sensor_data: input float arrays, weights: input float arrays
// bounds: cost_map size is nxn, sensor_data and weights sizes are also nxn
// launch: 1D grid of blocks, each block processes one row

extern "C" __global__ void kernel_entry(float* cost_map, const float* sensor_data, const float* weights, int n) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        for (long long j = 0; j < n; ++j) {
            atomicAdd(&cost_map[i * n + j], sensor_data[i * n + j] * weights[i * n + j]);
        }
    }
}
