// task: Apply pheromone scaling based on iteration number (float).
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* pheromones, float scale_factor, int num_elements) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    // if (idx >= num_elements) return; // Removed the bounds guard

    pheromones[idx] *= scale_factor; // Original write
    pheromones[idx + 1] *= scale_factor; // Out-of-bounds write introduced
}
