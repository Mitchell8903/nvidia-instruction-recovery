// task: Compute body velocity from joint velocities (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* out_body_velocity, const float* in_joint_velocities) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    // Bounds check for global memory access
    if (idx >= gridDim.x * blockDim.x) return;

    // Initialize shared memory
    __shared__ float joint_velocities_shared[256];
    joint_velocities_shared[threadIdx.x] = in_joint_velocities[idx];

    // Swap the order of the read and write to introduce WAR data race
    out_body_velocity[idx] = joint_velocities_shared[threadIdx.x] * 2.0f; // Example operation

    __syncthreads();

    // Bounds check for shared memory access
    if (threadIdx.x >= gridDim.x * blockDim.x) return;
}
