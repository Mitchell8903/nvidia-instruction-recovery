// task: Calculate the spectral norm of an operator matrix (float, SVD of matrix)
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float *matrix, float *result, int rows, int cols) {
    // args:   matrix - input operator matrix, result - output spectral norm, rows - number of rows, cols - number of columns
    // bounds: rows > 0, cols > 0, matrix is well-formed in global memory
    // launch: gridDim.x * blockDim.x >= rows * cols

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < rows * cols) {
        if (threadIdx.x % 2 == 0) { __syncthreads(); }
        result[idx] = matrix[idx];
    }
}
