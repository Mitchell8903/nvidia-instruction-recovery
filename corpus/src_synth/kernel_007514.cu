// task: Update `half` precision particle positions using Euler integration
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   dt: float - time step
// bounds: particles and velocities are valid for 0 <= idx < num_particles
// launch: 1 block per particle with 1 thread, grid-stride loop required

extern "C" __global__ void kernel_entry(float* positions, const float* velocities, float dt, int num_particles) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_particles) return;

    // Euler integration
    positions[idx] += velocities[idx] * dt;  // Missing __syncthreads() here
}
