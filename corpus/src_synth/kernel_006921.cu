// task: Apply a global temperature scaling factor to particle velocities (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   vel_ptr: pointer to float array containing particle velocities
// bounds: vel_ptr points to an array of size >= num_particles * 3, valid indices are [0, num_particles*3)
// launch: (num_particles + 255) / 256 blocks, each block processes up to 256 particles

__device__ void apply_temperature_scale(float *vel_ptr, const float scale, const int index) {
    if (index >= 0 && index < 3) {
        vel_ptr[index] *= scale;
    }
}

extern "C" __global__ void kernel_entry(float *vel_ptr, const float scale, const int num_particles) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_particles) {
        apply_temperature_scale(vel_ptr, scale, 3 * idx);
        apply_temperature_scale(vel_ptr, scale, 3 * idx + 1);
        if (threadIdx.x % 2 == 0) { // Introduce divergence
            __syncthreads();
        }
        apply_temperature_scale(vel_ptr, scale, 3 * idx + 2);
    }
}
