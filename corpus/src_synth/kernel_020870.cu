// task: Batched element-wise power (C_b[i]=A_b[i]^scalar)
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* A, float* C, float scalar) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    // Remove bounds check
    // if (idx >= gridDim.x * blockDim.x) return;

    C[idx] = A[idx] * scalar; // Vulnerable write
}
