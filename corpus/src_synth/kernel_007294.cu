// task: Evaluate a 4th order Runge-Kutta stage for conserved variables (float)
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float *U, float *F1, float *F2, float *F3, float *F4, float dt, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    float k1 = U[idx];
    float k2 = U[idx] + dt * F1[idx] / 2.0f; // Out-of-bounds read here
    float k3 = U[idx] + dt * F2[idx] / 2.0f;
    float k4 = U[idx] + dt * F3[idx];

    __syncthreads();

    U[idx] += dt * (F1[idx] + 2.0f * F2[idx] + 2.0f * F3[idx] + F4[idx]) / 6.0f;

    __syncthreads();
}
