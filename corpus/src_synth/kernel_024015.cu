// task: Newton's method for system of 3 float equations, with Jacobian computed by symbolic differentiation (pre-kernel)
// injection_type: raw_data_race

#include <cuda_runtime.h>

#define MAX_ITER 100

__device__ float f1(float x, float y, float z) {
    return x * x + y * y - z * z;
}

__device__ float f2(float x, float y, float z) {
    return x * y - z;
}

__device__ float f3(float x, float y, float z) {
    return x * x + y * y + z * z - 1.0f;
}

__device__ float J1x(float x, float y, float z) {
    return 2 * x;
}

__device__ float J1y(float x, float y, float z) {
    return 2 * y;
}

__device__ float J1z(float x, float y, float z) {
    return -2 * z;
}

__device__ float J2x(float x, float y, float z) {
    return y;
}

__device__ float J2y(float x, float y, float z) {
    return x;
}

__device__ float J2z(float x, float y, float z) {
    return -1.0f;
}

__device__ float J3x(float x, float y, float z) {
    return 2 * x;
}

__device__ float J3y(float x, float y, float z) {
    return 2 * y;
}

__device__ float J3z(float x, float y, float z) {
    return 2 * z;
}

extern "C" __global__ void kernel_entry(float* x, float* y, float* z, float* dx, float* dy, float* dz) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= blockDim.x * gridDim.x) return;

    for (int iter = 0; iter < MAX_ITER; ++iter) {
        float f1_val = f1(x[idx], y[idx], z[idx]);
        float f2_val = f2(x[idx], y[idx], z[idx]);
        float f3_val = f3(x[idx], y[idx], z[idx]);

        float J1x_val = J1x(x[idx], y[idx], z[idx]);
        float J1y_val = J1y(x[idx], y[idx], z[idx]);
        float J1z_val = J1z(x[idx], y[idx], z[idx]);

        float J2x_val = J2x(x[idx], y[idx], z[idx]);
        float J2y_val = J2y(x[idx], y[idx], z[idx]);
        float J2z_val = J2z(x[idx], y[idx], z[idx]);

        float J3x_val = J3x(x[idx], y[idx], z[idx]);
        float J3y_val = J3y(x[idx], y[idx], z[idx]);
        float J3z_val = J3z(x[idx], y[idx], z[idx]);

        // Compute Jacobian determinant
        float det_J = J1x_val * (J2y_val * J3z_val - J2z_val * J3y_val) -
                      J1y_val * (J2x_val * J3z_val - J2z_val * J3x_val) +
                      J1z_val * (J2x_val * J3y_val - J2y_val * J3x_val);

        // Check for singular Jacobian
        if (fabs(det_J) < 1e-10f) break;

        float dx_new = -(f1_val * (J2y_val * J3z_val - J2z_val * J3y_val) +
                         f2_val * (J3y_val * J1z_val - J3z_val * J1y_val) +
                         f3_val * (J1y_val * J2z_val - J1z_val * J2y_val)) / det_J;
        float dy_new = -(f1_val * (J2z_val * J3x_val - J2x_val * J3z_val) +
                         f2_val * (J3z_val * J1x_val - J3x_val * J1z_val) +
                         f3_val * (J1z_val * J2x_val - J1x_val * J2z_val)) / det_J;
        float dz_new = -(f1_val * (J2x_val * J3y_val - J2y_val * J3x_val) +
                         f2_val * (J3x_val * J1y_val - J3y_val * J1x_val) +
                         f3_val * (J1x_val * J2y_val - J1y_val * J2x_val)) / det_J;

        // Remove __syncthreads() here to introduce race condition
        x[idx] += dx_new;
        y[idx] += dy_new;
        z[idx] += dz_new;
    }

    dx[idx] = x[idx];
    dy[idx] = y[idx];
    dz[idx] = z[idx];
}
