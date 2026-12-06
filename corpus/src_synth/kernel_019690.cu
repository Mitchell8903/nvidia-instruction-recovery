// task: Element-wise matrix multiplication (float, 3x3).
// injection_type: oob_read

#include <cuda_runtime.h>

// args: A - input matrix a, B - input matrix b, C - output matrix c
// bounds: A and B are 3x3 matrices, C is also a 3x3 matrix
// launch: Grid of size (1,1), Block of size (3,3)

extern "C" __global__ void kernel_entry(float* A, float* B, float* C) {
    const int row = blockIdx.x * blockDim.y + threadIdx.y;
    const int col = blockIdx.y * blockDim.x + threadIdx.x;

    if (row < 3 && col < 3) {
        float sum = 0.0f;
        for (int k = 0; k <= 3; ++k) { // out-of-bounds read
            sum += A[row * 3 + k] * B[k * 3 + col];
        }
        C[row * 3 + col] = sum;
    }
}
