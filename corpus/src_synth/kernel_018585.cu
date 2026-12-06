// task: Fused element-wise multiply and reciprocal (C = A / B_inv, float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   A - input array, B - reciprocal of input array, C - output array
// bounds: A, B, and C must have the same length
// launch: gridDim.x * blockDim.x >= len(A)
extern "C" __global__ void kernel_entry(float* A, float* B_inv, float* C, int len) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < len) {
        // Injected vulnerability: non-atomic write instead of atomicOp
        C[idx] = A[idx];  // WAW race here
    }
}
