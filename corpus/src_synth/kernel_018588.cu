// task: Compute squared difference (C = (A-B)^2, float)
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* A, float* B, float* C, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    float diff = A[idx] - B[idx];
    C[idx] = diff * diff;
}
