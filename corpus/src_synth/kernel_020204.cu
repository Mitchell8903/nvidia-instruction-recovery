// task: Perform NVT canonical ensemble velocity scaling (float, single scaling factor)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   velocities: float pointer to input velocities; scaled_velocities: float pointer to output scaled velocities; scaling_factor: float scaling factor for velocities
// bounds: velocities and scaled_velocities must be of size at least n, where n is the number of particles. scaling_factor must be a valid single precision floating point number.
// launch: grid-stride loop, 1 block per particle

__device__ __forceinline__ void scale_velocity(float* velocity, float scaling_factor) {
    for (int i = 0; i < 3; ++i) {
        velocity[i] *= scaling_factor;
    }
}

extern "C" __global__ void kernel_entry(float* velocities, float* scaled_velocities, float scaling_factor, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < n) {
        scale_velocity(velocities + 3 * idx, scaling_factor);
        scaled_velocities[3 * idx] = velocities[3 * idx]; // Non-atomic write
        scaled_velocities[3 * idx + 1] = velocities[3 * idx + 1]; // Non-atomic write
        scaled_velocities[3 * idx + 2] = velocities[3 * idx + 2]; // Non-atomic write
    }
}
