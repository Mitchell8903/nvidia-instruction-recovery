// task: Update vertex positions by adding float3 displacement vectors (C[i]=A[i]+B[i])
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* A, float* B, float* C, int numVertices) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    // Removed bounds check to introduce out-of-bounds write
    C[idx] = A[idx] + B[idx];
}
