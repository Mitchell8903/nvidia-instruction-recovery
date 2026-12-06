// task: Compute Legendre polynomial basis functions for DG (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   x - input float value in [-1, 1], n - degree of Legendre polynomial to compute [0, 32]
// bounds: none
// launch: one thread per value of x
extern "C" __global__ void kernel_entry(float *x, int *n, float *output) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    // Bounds check for x and n
    if (idx >= gridDim.x * blockDim.x || n[idx] < 0 || n[idx] > 32) return;
    
    float t = x[idx];
    int degree = n[idx];
    
    __shared__ float s_P[33];
    s_P[0] = 1.0f; // P_0(x)
    if (degree >= 1) {
        s_P[1] = t; // P_1(x)
    }
    
    for (int i = 2; i <= degree; ++i) {
        s_P[i] = ((2 * i - 1) * t * s_P[i - 1] - (i - 1) * s_P[i - 2]) / i;
    }
    
    // Removed __syncthreads() here to introduce WAR race
    output[idx] = s_P[degree];
}
