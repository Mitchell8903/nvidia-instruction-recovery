// task: Simulate particle positions with random walk (2D, float).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   particles - array of particle positions, n_particles - number of particles, dt - time step, rng_state - array of random states per particle
// bounds: particles is at least n_particles * 2 elements long, rng_state is at least n_particles elements long
// launch: gridDim.x * blockDim.x >= n_particles

extern "C" __global__ void kernel_entry(float* particles, int n_particles, float dt, unsigned int* rng_state) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_particles) return;

    // Bounds check
    if (idx < 0 || idx >= n_particles) return;

    // Random walk step
    __shared__ float shared_rng[16];
    int smem_idx = threadIdx.x % 16;
    if (threadIdx.x < 16) {
        shared_rng[smem_idx] = rng_state[idx];
    }
    __syncthreads();

    // Update position with random walk
    float dx = (shared_rng[smem_idx] * 2.0f - 1.0f) * dt;
    float dy = (shared_rng[smem_idx + 8] * 2.0f - 1.0f) * dt; // Using different state for y to avoid correlation
    particles[idx * 2] += dx;
    particles[idx * 2 + 1] += dy;

    __syncthreads();
}
