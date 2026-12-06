// task: Limit ragdoll joint velocity (float3 angular_vel, float max_vel, in-place update)
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ float clamp(float value, float min_value, float max_value) {
    return fmaxf(fminf(value, max_value), min_value);
}

extern "C" __global__ void kernel_entry(float3* angular_vel, const float* max_vel, int num_joints) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_joints) {
        float3 vel = angular_vel[idx];
        float max_vel_norm = max_vel[idx];
        float vel_norm = sqrtf(vel.x * vel.x + vel.y * vel.y + vel.z * vel.z);
        
        if (vel_norm > max_vel_norm) {
            float scale = max_vel_norm / vel_norm;
            angular_vel[idx].x *= scale; // Removed __syncthreads() here
            angular_vel[idx].y *= scale; // Removed __syncthreads() here
            angular_vel[idx].z *= scale; // Removed __syncthreads() here
        }
    }
}
