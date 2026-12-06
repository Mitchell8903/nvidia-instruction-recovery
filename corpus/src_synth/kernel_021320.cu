// task: Initialize float pheromone trails for TSP (tau[i][j]=initial_val)
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ void init_pheromones(float* tau, float initial_val, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    long long offset = idx * n;

    for (int i = 0; i < n; ++i) {
        // Injected WAW race: removed atomicAdd and replaced with non-atomic write
        tau[offset + i] = initial_val;
    }
}

extern "C" __global__ void kernel_entry(float* tau, float initial_val, int n) {
    init_pheromones(tau, initial_val, n);
}
