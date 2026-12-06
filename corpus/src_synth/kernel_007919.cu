// task: Compute `int` particle neighbor counts for all particles in parallel
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   d_particles - input array of particles (each int)
// bounds: 0 <= i < numParticles
// launch: grid-stride loop, block size configurable, shared memory not used
extern "C" __global__ void kernel_entry(int* d_particles, int numParticles) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numParticles) return;

    // Initialize count to zero
    int count = 0;

    // Assuming a simple neighbor check (e.g., within a fixed distance)
    for (int j = 0; j < numParticles; ++j) {
        if (idx != j && d_particles[idx] == d_particles[j]) {
            ++count;
        }
    }

    // Race condition: __syncthreads() missing here
    // Store the count back to global memory
    d_particles[idx] = count;
}
