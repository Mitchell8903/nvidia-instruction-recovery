// task: Calculate pressure force using L2 cache hints for particle data access (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   particles: pointer to array of particles (float), n_particles: number of particles, pressure: float
// bounds: n_particles > 0, particles pointer is valid for at least n_particles * 3 elements
// launch: grid_size * block_size >= n_particles

__device__ void load_with_cache_hints(float* particles, int index, float& x, float& y, float& z) {
    x = __ldca(&particles[index * 3 + 0]);
    y = __ldca(&particles[index * 3 + 1]);
    z = __ldca(&particles[index * 3 + 2]);
}

__device__ void store_with_cache_hints(float* particles, int index, float x, float y, float z) {
    __stwb(&particles[index * 3 + 0], x);
    __stwb(&particles[index * 3 + 1], y);
    __stwb(&particles[index * 3 + 2], z);
}

extern "C" __global__ void kernel_entry(float* particles, int n_particles, float pressure) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= n_particles) return;

    float x, y, z;
    load_with_cache_hints(particles, idx + 1, x, y, z); // Shift read index by +1

    // Calculate pressure force
    x *= pressure;
    y *= pressure;
    z *= pressure;

    store_with_cache_hints(particles, idx, x, y, z);
}
