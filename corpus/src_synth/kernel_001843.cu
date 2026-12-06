// task: Batched element-wise addition of a vector to each column of a matrix for float32
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ float add(float a, float b) {
    return a + b;
}

extern "C" __global__ void kernel_entry(float* A, float* B, float* C, int rows, int cols) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < rows * cols) {  // Remove this check to introduce the out-of-bounds write
        int row = idx / cols;
        int col = idx % cols;
        C[idx] = add(A[idx], B[col]);
    }
}
