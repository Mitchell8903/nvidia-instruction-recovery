// task: Estimate joint limits violation for N robot configurations (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ bool is_within_limit(float position, float min_limit, float max_limit) {
    return position >= min_limit && position <= max_limit;
}

extern "C" __global__ void kernel_entry(float *x_n, float *y_n, float *joint_limits_min, float *joint_limits_max, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        bool within_limit_x = is_within_limit(x_n[idx], joint_limits_min[idx], joint_limits_max[idx]);
        bool within_limit_y = is_within_limit(y_n[idx], joint_limits_min[idx], joint_limits_max[idx]);
        // Introduce barrier divergence
        if (threadIdx.x % 2 == 0) {
            __syncthreads();
        }
        // Output whether configuration idx violates any joint limits
        if (!within_limit_x || !within_limit_y) {
            // Mark as violation (example output method)
            x_n[idx] = -1.0f;
            y_n[idx] = -1.0f;
        }
    }
}
