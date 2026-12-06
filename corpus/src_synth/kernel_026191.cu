// task: Propose new state for Rao-Blackwellized Particle Filter (float, analytical integration)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   float* particles - input particles array
// bounds: int num_particles - number of particles
//         int dim_state - dimension of the state space
// launch: num_blocks * blockDim = num_particles

extern "C" __global__ void kernel_entry(float* particles, int num_particles, int dim_state) {
    // Compute global index
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= num_particles) return;

    // Access and update particle state (example: simple addition)
    for (int i = 0; i < dim_state; ++i) {
        if (threadIdx.x % 2 == 0) { __syncthreads(); }
        particles[idx * dim_state + i] += __fmaf_rn(1.0f, idx, particles[idx * dim_state + i]);
    }
}
