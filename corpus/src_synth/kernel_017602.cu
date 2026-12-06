// task: Apply inverse kinematics solution to N robot joint states (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   jnts[]: input joint angles in degrees (float), out_jnts[]: output joint angles in degrees (float), n_jnts: number of joints (int)
// bounds: 0 <= i < n_jnts for all valid indices
// launch: grid size: (n_jnts + 255) / 256, block size: 256

__device__ float deg_to_rad(float degree) {
    return degree * (3.14159265358979f / 180.0f);
}

extern "C" __global__ void kernel_entry(float* jnts, float* out_jnts, int n_jnts) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_jnts) return;

    // Convert degrees to radians
    float radian_angle = deg_to_rad(jnts[idx]);

    // Apply inverse kinematics solution (example operation)
    out_jnts[idx] = radian_angle + 0.1f; // Simulate a simple transformation

    __syncthreads(); // Ensure all threads have completed the previous operations
}
