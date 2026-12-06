// task: Standard GEMM (C=A*B, half)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   A - input matrix a, B - input matrix b, C - output matrix c
// bounds: none, assumes matrices are large enough to fit in shared memory
// launch: grid stride loop with block size 16x16
extern "C" __global__ void kernel_entry(float* A, float* B, float* C) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < blockDim.y && col < blockDim.x) {
        float sum = 0.0f;
        for (int k = 0; k <= blockDim.y; ++k) { // Change to k <= blockDim.y
            sum += A[row * blockDim.y + k] * B[k * blockDim.x + col]; // Out of bounds write here
        }
        C[row * blockDim.x + col] = sum;
    }
}
