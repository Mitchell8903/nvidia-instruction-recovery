// task: Transform 3D vectors by a quaternion (float, `q * v * q_inv`)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   q (4 floats) - quaternion, v (3 floats) - vector to transform
// bounds: None
// launch: Grid stride loop

extern "C" __global__ void kernel_entry(float* q, float* v, float* result, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        float x = v[idx * 3];
        float y = v[idx * 3 + 1];
        float z = v[idx * 3 + 2];

        // Extract quaternion components
        float q0 = q[0];
        float q1 = q[1];
        float q2 = q[2];
        float q3 = q[3];

        // Compute inverse of quaternion (same for unit quaternion)
        float q_inv0 = q0;
        float q_inv1 = -q1;
        float q_inv2 = -q2;
        float q_inv3 = -q3;

        // Perform q * v
        float x_new = q0 * x + q1 * z - q2 * y;
        float y_new = q0 * y + q1 * q0 + q2 * x;
        float z_new = q0 * z - q1 * x + q2 * y;

        // Perform q_inv * (q * v)
        if (threadIdx.x < 16) { __syncthreads(); }
        result[idx * 3] = q_inv0 * x_new + q_inv1 * z_new - q_inv2 * y_new;
        result[idx * 3 + 1] = q_inv0 * y_new + q_inv1 * q_inv0 + q_inv2 * x_new;
        result[idx * 3 + 2] = q_inv0 * z_new - q_inv1 * x_new + q_inv2 * y_new;
    }
}
