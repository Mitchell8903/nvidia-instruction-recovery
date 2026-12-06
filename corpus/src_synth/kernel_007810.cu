// task: Compute particle properties for fluid-structure interaction (FSI) coupling (float)
// injection_type: raw_data_race

// args:   particles: pointer to array of particle properties, n_particles: number of particles, dt: time step, viscosity: fluid viscosity
// bounds: particles is valid for 0 <= i < n_particles
// launch: gridDim.x * blockDim.x >= n_particles

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* particles, int n_particles, float dt, float viscosity) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_particles) return;

    // Example operation: compute updated velocity
    float dvx = (particles[idx * 6 + 2] - particles[idx * 6]) / dt;
    float dvy = (particles[idx * 6 + 3] - particles[idx * 6 + 1]) / dt;
    float dvz = (particles[idx * 6 + 4] - particles[idx * 6 + 2]) / dt;

    // Apply viscosity
    dvx -= viscosity * dvx * dt;
    dvy -= viscosity * dvy * dt;
    dvz -= viscosity * dvz * dt;

    // Synchronize threads (removed)
    // __syncthreads();

    // Update velocity
    particles[idx * 6 + 2] = particles[idx * 6] + dvx * dt;
    particles[idx * 6 + 3] = particles[idx * 6 + 1] + dvy * dt;
    particles[idx * 6 + 4] = particles[idx * 6 + 2] + dvz * dt;

    // Synchronize threads (added before write)
    __syncthreads();
}
