// task: Raster element-wise bitwise XOR (C[i]=A[i]^B[i], uint)
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ uint xor_elements(const uint& a, const uint& b) {
    return a ^ b;
}

extern "C" __global__ void kernel_entry(uint* C, const uint* A, const uint* B, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= N) {  // Change: remove bounds guard
        C[idx] = xor_elements(A[idx], B[idx]);  // Change: write one past the allocated range
    }
}
