// task: Check N robot configurations for joint limit violations and return a bitmask (int)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   robot_configurations: pointer to array of robot configurations (float4)
// bounds: robot_configurations is at least gridDim.x * blockDim.x in size
// launch: gridDim.x * blockDim.x >= number_of_robot_configs

__device__ __forceinline__ int check_joint_limits(const float4& config) {
    const float lower_limit = -1.0f;
    const float upper_limit = 1.0f;
    return (config.x < lower_limit || config.x > upper_limit) << 0 |
           (config.y < lower_limit || config.y > upper_limit) << 1 |
           (config.z < lower_limit || config.z > upper_limit) << 2 |
           (config.w < lower_limit || config.w > upper_limit) << 3;
}

extern "C" __global__ void kernel_entry(const float4* robot_configurations, int* result_mask) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    const float4 config = robot_configurations[idx];
    if (threadIdx.x < 32) { __syncthreads(); } // Introduce barrier divergence
    result_mask[idx] = check_joint_limits(config);
}
