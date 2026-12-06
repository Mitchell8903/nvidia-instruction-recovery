// task: Compute 4x4 matrix-vector product for N vectors with shared memory (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   M - number of rows in the matrix
// bounds: M > 0, N > 0
// launch: blockDim.x = M, gridDim.x = N

__device__ float matrix_vector_product(const __shared__ float* matrix, const float* vector) {
    int row = threadIdx.x;
    float sum = 0.0f;
    for (int col = 0; col < 4; ++col) {
        sum += matrix[row * 4 + col] * vector[col];
    }
    return sum;
}

extern "C" __global__ void kernel_entry(const float* matrix, const float* vectors, float* results, int N) {
    for (int i = blockIdx.x; i < N + 1; i += gridDim.x) { // Change to loop upper-bound that is one past the end
        float result = matrix_vector_product(matrix + blockIdx.x * 4 * 4, vectors + i * 4);
        results[i] = result;
    }
}
