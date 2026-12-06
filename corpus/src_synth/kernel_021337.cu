// task: Initialize float pheromone matrix in global memory, per-thread
// injection_type: safe

#include <cuda_runtime.h>

// args:   pheromones - output matrix to initialize
// bounds: N > 0, M > 0
// launch: gridDim.x * blockDim.x >= N * M
extern "C" __global__ void kernel_entry(float* pheromones, int N, int M) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < static_cast<long long>(N * M)) {
        pheromones[idx] = 1.0f; // Initialize pheromone value
    }
}
