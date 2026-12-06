// task: Update particle positions (half) by adding velocities and applying simple bounds in one kernel.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   pos: pointer to particle positions (float)
//         vel: pointer to particle velocities (float)
//         bounds_min: minimum bounds for particles (float)
//         bounds_max: maximum bounds for particles (float)
// launch: gridDim.x * blockDim.x = number of particles
extern "C" __global__ void kernel_entry(float* pos, float* vel, float bounds_min, float bounds_max) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < blockDim.x * gridDim.x) {
        __shared__ float s_pos[1];
        __shared__ float s_vel[1];

        s_pos[0] = pos[idx];
        s_vel[0] = vel[idx];
        __syncthreads();

        float new_pos = s_pos[0] + s_vel[0];
        if (new_pos < bounds_min) {
            new_pos = bounds_min;
        } else if (new_pos > bounds_max) {
            new_pos = bounds_max;
        }

        pos[idx + 1] = new_pos; // Out-of-bounds write
    }
}
