// task: Fused element-wise multiplication and add (float, C[i] = A[i] * B[i] + D[i])
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* C, const float* A, const float* B, const float* D) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    // Removed bounds check to introduce out-of-bounds read vulnerability
    // if (idx >= C->length) return;

    C[idx] = A[idx] * B[idx + 1] + D[idx]; // Shifted index by +1
}
