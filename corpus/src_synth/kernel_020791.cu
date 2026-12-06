// task: Tensor element-wise greater than or equal (C[i]=A[i]>=B[i])
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   A - input tensor 1, B - input tensor 2, C - output tensor
// bounds: All tensors have the same dimensions and are at least 1x1.
// launch: Grid-stride loop over elements.

__device__ bool greaterOrEqual(float a, float b) {
    return a >= b;
}

extern "C" __global__ void kernel_entry(const float* A, const float* B, float* C, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx <= size) {  // Change this to introduce out-of-bounds read
        C[idx] = greaterOrEqual(A[idx], B[idx]);
    }
}
