// task: Dynamically adjust particle counts (float) by spawning new particles.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   float* particles - pointer to array of particle floats
// bounds: 0 <= idx < num_particles, 0 <= num_particles <= gridDim.x * blockDim.x
// launch: Launch with enough threads to cover the number of particles

__device__ float adjust_particle(float p) {
    // Example adjustment: add a small random value to each particle
    return p + __sinf(p) * 0.1f;
}

extern "C" __global__ void kernel_entry(float* particles, int num_particles) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx <= num_particles) { // Out-of-bounds write vulnerability
        particles[idx] = adjust_particle(particles[idx]);
    }
}
