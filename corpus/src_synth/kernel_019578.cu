// task: Compute projection matrix P (K * [R|t], float).
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* K, float* R, float* t, float* P) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4 || i % 2 == 1) return; // Only compute even indices for matrix P

    __shared__ float K_sh[9];
    __shared__ float R_sh[9];
    __shared__ float t_sh[3];

    if (threadIdx.x < 9) {
        K_sh[threadIdx.x] = K[threadIdx.x];
        R_sh[threadIdx.x] = R[threadIdx.x]; // WAW race introduced here
    }
    if (threadIdx.x < 3) {
        t_sh[threadIdx.x] = t[threadIdx.x];
    }
    __syncthreads();

    int row = i / 2;
    int col = i % 2;

    float result = 0.0f;
    for (int k = 0; k < 3; ++k) {
        result += K_sh[row * 3 + k] * R_sh[k * 3 + col];
    }
    if (col == 1) {
        result += t_sh[row];
    }

    P[i] = result;
}
