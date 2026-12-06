// task: Aggregate pheromone updates from multiple blocks into a final matrix using atomics (float).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   d_pheromones: [out] Final aggregated pheromone matrix, float*.
// bounds: gridDim.x * blockDim.x threads per block, linearized 2D array indices.
// launch: 1 block per row of the pheromone matrix.

extern "C" __global__ void kernel_entry(float* d_pheromones, const float* d_updates, int width) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= width * width - 1) { // Out-of-bounds read here
        atomicAdd(&d_pheromones[idx], d_updates[idx]);
    }
}
