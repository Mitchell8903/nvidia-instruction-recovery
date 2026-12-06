// task: Integrate joint velocities to get new joint positions (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    float* joint_positions,
    float* joint_velocities,
    int num_joints,
    float time_step) {
    
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_joints) return;

    if (threadIdx.x % 2 == 0) { __syncthreads(); }
    joint_positions[idx] += joint_velocities[idx] * time_step;
}
