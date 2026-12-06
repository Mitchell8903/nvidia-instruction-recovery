// task: Calculate absolute difference of two `float` audio streams (C[i] = abs(A[i] - B[i]))
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float *A, float *B, float *C, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    C[idx] = fabsf(A[idx] - B[idx]);
}
