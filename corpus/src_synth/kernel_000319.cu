// task: GEMM (float) C=A*B, C with non-unit leading dimension
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ float dot_product(float* A, float* B, int lda, int cols) {
    float sum = 0.0f;
    for (int j = 0; j < cols; ++j) {
        sum += A[j] * B[j * lda];
    }
    return sum;
}

extern "C" __global__ void kernel_entry(float* A, float* B, float* C, int lda, int rows, int cols) {
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < rows && col < cols) {
        float value = dot_product(A + row * cols, B + col, lda, cols);
        C[row * lda + col] = value;  // WAW race introduced here
    }
}
