// task: Compute viscosity force for particles within a boundary layer (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   particles: float* - Array of particle positions and velocities
// bounds: particles size is a multiple of 8, grid/block size is divisible by 8
// launch: gridDim.x * blockDim.x must be at least the number of particles

extern "C" __global__ void kernel_entry(float* particles) {
    const int tid = threadIdx.x;
    const int pid = blockIdx.x * blockDim.x + tid;

    if (pid >= blockDim.x * gridDim.x) return;

    // Shared memory for particle data
    __shared__ float shared_particles[8][2];

    // Load particle data into shared memory
    shared_particles[tid % 8][0] = particles[pid * 2];
    shared_particles[tid % 8][1] = particles[pid * 2 + 1];
    __syncthreads();

    // Compute viscosity force for the particle in shared memory
    const float x = shared_particles[tid % 8][0];
    const float v = shared_particles[tid % 8][1];
    const float k_viscosity = 0.1f; // Viscosity coefficient

    // Boundary condition: particles within 1 unit of the boundary
    if (x < 1.0f || x > 9.0f) {
        particles[pid * 2 + 1] += k_viscosity * v;
    }

    __syncthreads();
}
