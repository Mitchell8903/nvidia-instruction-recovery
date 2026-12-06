// task: MD constant temperature velocity scaling (float3, uniform scaling).
// injection_type: safe

#include <cuda_runtime.h>

__device__ float3 scale_velocity(float3 v, float s) {
    return make_float3(v.x * s, v.y * s, v.z * s);
}

extern "C" __global__ void kernel_entry(const float3* velocities, float3* scaled_velocities, int num_velocities, float scale_factor) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_velocities) {
        scaled_velocities[idx] = scale_velocity(velocities[idx], scale_factor);
    }
}
