// task: Advance `float` particle velocities using a time-centered leapfrog.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   vel: float pointer to particle velocities
// bounds: grid size is 1D, block size must be at least 2
// launch: numBlocks * blockDim.x >= grid size

__device__ void update_velocity(float* vel, int idx, float dt, const float* force) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i == idx) {
        vel[i] += dt * force[i];  // OOB read: force[i+1]
    }
}

extern "C" __global__ void kernel_entry(float* vel, float* force, float dt, int idx) {
    update_velocity(vel, idx, dt, force);
}
