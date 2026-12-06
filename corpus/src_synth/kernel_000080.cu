// task: Vector element-wise product (C[i]=A[i]*B[i]) complex<float>
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ void multiply(const float* A, const float* B, float* C, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i <= n) {  // Introduce out-of-bounds write by weakening the bounds guard
        C[i] = A[i] * B[i];
    }
}

extern "C" __global__ void kernel_entry(const float* A, const float* B, float* C, int n) {
    multiply(A, B, C, n);
}
