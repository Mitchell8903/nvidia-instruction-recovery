// task: Update particle positions (float) by adding current velocities.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   float *positions - pointer to array of particle positions
// bounds: positions is allocated with at least num_particles elements
// launch: gridDim.x, blockDim.x must be 1; num_particles > 0

extern "C" __global__ void kernel_entry(float *positions, const float *velocities, int num_particles) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx >= num_particles) return;

    positions[idx] = velocities[idx]; // Injected write-after-write data race
}
