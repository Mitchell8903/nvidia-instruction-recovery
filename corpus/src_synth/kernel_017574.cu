// task: Calculate N link accelerations given joint velocities, joint accelerations, and Jacobians (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   n: number of joints
// bounds: 0 <= i < n for all accesses
// launch: grid-stride loop, synchronize after each write to shared memory

__device__ float clamp(float value) {
    return max(-1.0f, min(1.0f, value));
}

extern "C" __global__ void kernel_entry(int n, const float* joint_velocities, const float* joint_accelerations, const float* jacobians, float* link_accelerations) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    float velocity = joint_velocities[idx];
    float acceleration = joint_accelerations[idx];
    float jacobian = jacobians[idx];

    // Calculate link acceleration using the given formula
    float link_acc = velocity * jacobian + acceleration;

    // Clamp the result to avoid unrealistic values
    link_acc = clamp(link_acc);

    // Store the result in global memory
    link_accelerations[idx] = link_acc;
}
