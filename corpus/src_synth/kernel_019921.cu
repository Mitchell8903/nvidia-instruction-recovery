// task: Extract diagonal from a matrix (float).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   matrix: input matrix, n: size of the matrix (n x n)
// bounds: matrix is a valid pointer to an n x n float array
// launch: gridDim.x * blockDim.x >= n

__device__ float safe_access(float* matrix, int row, int col, int n) {
    if (row >= 0 && row < n && col >= 0 && col < n) {
        return matrix[row * n + col];
    } else {
        return 0.0f; // or handle out-of-bounds in another way
    }
}

extern "C" __global__ void kernel_entry(float* matrix, float* output, int n) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < n) {
        output[index] = safe_access(matrix, index, index, n); // Remove if (threadIdx.x == 0)
    }
}
