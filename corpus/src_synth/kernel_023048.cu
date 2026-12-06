// task: Update particle positions (float) for all particles in a multi-swarm setup.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   float* positions - Pointer to the array of particle positions.
// bounds: positions is valid for all indices from 0 to num_particles * dimensions.
// launch: Each thread updates one particle's position based on its index.

extern "C" __global__ void kernel_entry(float* positions, int num_particles, int dimensions) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(num_particles * dimensions)) return;

    // Assuming each particle has 'dimensions' components
    const int particle_idx = idx / dimensions;
    const int component_idx = idx % dimensions;

    // Simple update: move each component by 0.1 units
    positions[idx + 1] += 0.1f;  // Out-of-bounds write here
}
