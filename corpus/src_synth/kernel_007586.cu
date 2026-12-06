// task: Update particle velocities using Velocity Verlet in-place (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   pos (input/output), vel (input/output), acc (input), dt (input)
// bounds: pos and vel have same dimensions, acc has same dimensions as pos, dt is a scalar
// launch: grid-stride loop, each thread handles one particle

__device__ void update_vel(float* pos, float* vel, const float* acc, float dt, int idx) {
    // Bounds check for global memory access
    if (idx >= 0 && idx < blockDim.x * gridDim.x) {
        // Velocity Verlet update step
        vel[idx] += acc[idx] * dt;  // Removed __syncthreads()
    }
}

extern "C" __global__ void kernel_entry(float* pos, float* vel, const float* acc, float dt) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Call the helper function to update velocity in-place
    update_vel(pos, vel, acc, dt, idx);
}
