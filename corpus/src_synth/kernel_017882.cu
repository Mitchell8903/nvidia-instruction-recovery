// task: Compute inverse kinematics for a simple 2-DOF arm (float, analytical, in-place).
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ void inverse_kinematics(float theta1_in, float theta2_in, float* x_out, float* y_out) {
    *x_out = cos(theta1_in) + cos(theta1_in + theta2_in);
    *y_out = sin(theta1_in) + sin(theta1_in + theta2_in);
}

extern "C" __global__ void kernel_entry(float* theta1, float* theta2, float* x, float* y, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= n) {  // Injection: remove bounds guard
        inverse_kinematics(theta1[idx], theta2[idx], &x[idx], &y[idx]);
    }
}
