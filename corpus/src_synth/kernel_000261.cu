// task: Matrix element-wise power (C[i][j]=pow(A[i][j], p)) float
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   A - input matrix as float pointer, B - output matrix as float pointer, p - power value as float, rows - number of rows in the matrix, cols - number of columns in the matrix
// bounds: 0 <= i < rows, 0 <= j < cols, A and B are properly allocated
// launch: dim3 grid(rows), dim3 block(cols / blockDim.x)
extern "C" __global__ void kernel_entry(float* A, float* B, float p, int rows, int cols) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < cols) {
        for (int i = 0; i <= rows; ++i) { // Out-of-bounds write here
            const int global_idx = i * cols + idx;
            B[global_idx] = powf(A[global_idx], p);
        }
    }
}
