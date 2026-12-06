// task: Update particle properties based on their new sorted order (reordering, float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   particles: array of particle properties (x, y, z)
// bounds: grid size matches number of particles
// launch: grid.x = number of particles / blockDim.x

__device__ void reorderParticles(float* particles, int idx) {
    // Reorder logic here (e.g., swap elements based on idx)
}

extern "C" __global__ void kernel_entry(float* particles, int* order) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= gridDim.x * blockDim.x) {  // Change to out-of-bounds read
        reorderParticles(particles, order[idx]);
    }
}
