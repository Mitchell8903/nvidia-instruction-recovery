// task: Update particle positions (float) for MOPSO, applying simple bounds.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   pos: float* - particle positions, vel: float* - velocities, bounds: const float2* - position bounds, n_particles: int - number of particles, dt: float - time step
// bounds: bounds[0] is min bound, bounds[1] is max bound
// launch: 1D grid with n_particles threads

__device__ float clamp(float value, float min_val, float max_val) {
    return max(min(value, max_val), min_val);
}

extern "C" __global__ void kernel_entry(float* pos, const float* vel, const float2* bounds, int n_particles, float dt) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= n_particles) return;

    pos[idx] += vel[idx] * dt; // Shifted by 1 index
    pos[idx + 1] = clamp(pos[idx], bounds[idx].x, bounds[idx].y); // Out-of-bounds write
}
