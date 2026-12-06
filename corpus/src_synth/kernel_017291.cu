// task: Blend ragdoll joint torques with animation-derived torques (float3 anim_torque, physics_torque, float blend_factor)
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ float3 blend_torques(float3 anim_torque, float3 physics_torque, float blend_factor) {
    return make_float3(
        (1 - blend_factor) * anim_torque.x + blend_factor * physics_torque.x,
        (1 - blend_factor) * anim_torque.y + blend_factor * physics_torque.y,
        (1 - blend_factor) * anim_torque.z + blend_factor * physics_torque.z
    );
}

extern "C" __global__ void kernel_entry(float3* output, float3* anim_torques, float3* physics_torques, float* blend_factors, int num_joints) {
    const long long joint_index = blockIdx.x * blockDim.x + threadIdx.x;
    if (joint_index >= num_joints) return;

    // Introduce raw data race by removing __syncthreads()
    output[joint_index] = blend_torques(anim_torques[joint_index], physics_torques[joint_index], blend_factors[joint_index]);
}
