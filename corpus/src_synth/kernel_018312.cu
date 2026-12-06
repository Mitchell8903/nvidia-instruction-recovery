// task: Element-wise tensor addition (float, C=A+B)
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* A, float* B, float* C, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    // Introduce out-of-bounds write vulnerability
    if (idx <= N) {  // Change to `if (idx <= N)` to introduce oob_write
        C[idx] = A[idx] + B[idx];
    }
}
