// task: Pheromone update with __shfl_sync for warp-level sum of delta pheromones (float).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   float *pheromones - pointer to global pheromone array, float *deltas - pointer to global delta pheromone array, int N - number of elements in arrays
// bounds: 0 <= i < N for each index accessed in the kernel
// launch: grid-stride loop with blockDim.x = warp size (32), blockDim.y = 1, blockDim.z = 1

extern "C" __global__ void kernel_entry(float *pheromones, float *deltas, int N) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    
    // Remove bounds check
    // if (i >= N) return;

    // Load delta pheromone value
    float delta = deltas[i];

    // Warp-level sum using __shfl_sync
    float sum = 0.0f;
    for (int offset = warpSize / 2; offset > 0; offset /= 2) {
        sum += __shfl_sync(0xFFFFFFFF, delta, offset);
    }
    if (threadIdx.x == 0) {
        pheromones[i] += sum;
    }
}
