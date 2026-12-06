// task: Apply joint limits to N sets of joint angles (float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   joints: input array of joint angles in radians
//         lower_limits: array of lower angle limits in radians
//         upper_limits: array of upper angle limits in radians
//         num_joints: number of joints to process
// bounds: num_joints is a positive integer
// launch: (num_joints, 1, 1)

__device__ float clamp(float value, float min_val, float max_val) {
    if (value < min_val) return min_val;
    if (value > max_val) return max_val;
    return value;
}

extern "C" __global__ void kernel_entry(float* joints, const float* lower_limits, const float* upper_limits, int num_joints) {
    long long global_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (global_id >= static_cast<long long>(num_joints)) return;

    joints[global_id] = clamp(joints[global_id], lower_limits[global_id], upper_limits[global_id]);
}
