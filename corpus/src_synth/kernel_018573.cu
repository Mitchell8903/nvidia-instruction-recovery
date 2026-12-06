// task: Weighted element-wise sum (C = w1*A + w2*B, float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   C (output array), A (input array 1), B (input array 2), w1 (weight for A), w2 (weight for B)
// bounds: C, A, and B must have the same length. The length is a multiple of blockDim.x
// launch: Grid size must be at least ceil(length / blockDim.x)

__device__ float safeAdd(float a, float b) {
    return a + b;
}

extern "C" __global__ void kernel_entry(float* C, const float* A, const float* B, float w1, float w2) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int length = gridDim.x * blockDim.x;

    if (idx >= length) return;

    float a_val = A[idx];
    float b_val = B[idx];

    // Injected WAW data race: Remove the atomicAdd and replace with non-atomic write
    C[idx] = safeAdd(a_val * w1, b_val * w2);  // Replaced atomicAdd with non-atomic write
}
