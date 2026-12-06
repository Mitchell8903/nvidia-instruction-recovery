// task: Initialize particle positions (float) and velocities (float) in a single kernel.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   n_particles - number of particles to initialize
// bounds: n_particles > 0
// launch: grid-stride loop with dynamic shared memory for particle positions and velocities

extern "C" __global__ void kernel_entry(int n_particles, float* positions, float* velocities) {
    const int thread_id = threadIdx.x + blockIdx.x * blockDim.x;
    if (thread_id >= n_particles) return;

    // Initialize positions and velocities
    positions[thread_id] = static_cast<float>(thread_id);
    velocities[thread_id] = 0.0f;

    __syncthreads();

    // OOB read vulnerability: access element at index thread_id + 1
    float oob_value = positions[thread_id + 1];
}
