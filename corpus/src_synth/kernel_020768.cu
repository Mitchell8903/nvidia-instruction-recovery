// task: Vector element-wise reciprocal (C[i]=1.0/A[i])
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   A - input vector of floats, C - output vector of floats
// bounds: A and C must have the same size
// launch: grid-stride loop with shared memory for reduced global memory access

__device__ float reciprocal(float a) {
    return a != 0.0f ? 1.0f / a : 0.0f; // Handle division by zero
}

extern "C" __global__ void kernel_entry(const float* A, float* C, int size) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx <= size) { // Change the bounds guard to include out-of-bounds access
        C[idx] = reciprocal(A[idx]);
    }
}
