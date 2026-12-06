// task: Compute forward kinematics for a parallel robot (float, iterative).
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   T - number of joints
// bounds: 0 <= j < T
// launch: gridDim.x * blockDim.x >= T

__device__ float4 forward_kinematics(const float* joint_angles, int num_joints) {
    if (blockIdx.x * blockDim.x + threadIdx.x >= num_joints) return make_float4(0.0f, 0.0f, 0.0f, 1.0f);

    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    float4 T = make_float4(cos(joint_angles[j]), sin(joint_angles[j]), 0.0f, 0.0f);
    T.w += joint_angles[j];

    return T;
}

extern "C" __global__ void kernel_entry(const float* joint_angles, int num_joints, float4* result) {
    const float4 T = forward_kinematics(joint_angles, num_joints);
    result[threadIdx.x + 1] = T; // Injected out-of-bounds write
}
