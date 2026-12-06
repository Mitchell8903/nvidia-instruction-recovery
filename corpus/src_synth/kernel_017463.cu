// task: Compute spatial velocity from joint velocities (float)
// injection_type: safe

#include <cuda_runtime.h>

__device__ float compute_spatial_velocity(float q0, float q1, float dq0, float dq1) {
    return dq0 * q1 - dq1 * q0;
}

extern "C" __global__ void kernel_entry(const float* joint_velocities, float* spatial_velocities, int num_joints) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < num_joints) {
        float q0 = joint_velocities[idx * 2];
        float q1 = joint_velocities[idx * 2 + 1];
        float dq0 = joint_velocities[idx * 4 + 2];
        float dq1 = joint_velocities[idx * 4 + 3];
        
        spatial_velocities[idx] = compute_spatial_velocity(q0, q1, dq0, dq1);
    }
}
