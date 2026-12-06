// task: Biological network simulation (float, ODE solver, Runge-Kutta 4th order)
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* Y, const float* A, const float* B, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    float k1, k2, k3, k4;
    float y_old = Y[idx];
    float a_val = A[idx];
    float b_val = B[idx];

    // Runge-Kutta 4th order
    k1 = a_val * y_old + b_val;
    k2 = a_val * (y_old + k1 * 0.5f) + b_val;
    k3 = a_val * (y_old + k2 * 0.5f) + b_val;
    k4 = a_val * (y_old + k3) + b_val;

    Y[idx] = y_old + (k1 + 2.0f * k2 + 2.0f * k3 + k4) / 6.0f;
}
