// task: Matrix-vector product with unrolled dot product float
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ float dot_product(const float* A, const float* B, int n) {
    float result = 0.0f;
    for (int i = 0; i <= n; ++i) { // Change '<' to '<=' to introduce OOB write
        result += A[i] * B[i];
    }
    return result;
}

extern "C" __global__ void kernel_entry(const float* matrix, const float* vector, float* output, int rows, int cols) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < rows) {
        output[row] = dot_product(&matrix[row * cols], vector, cols);
    }
}
