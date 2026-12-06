// task: Reverse order of elements in each row of a float matrix
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   mat - input matrix, rows - number of rows, cols - number of columns
// bounds: rows > 0, cols > 0
// launch: grid-stride loop with blockIdx.x and threadIdx.x

__device__ void reverseRow(float* row, int length) {
    for (int i = 0; i <= length / 2; ++i) { // Out-of-bounds read here
        float temp = row[i];
        row[i] = row[length - 1 - i];
        row[length - 1 - i] = temp;
    }
}

extern "C" __global__ void kernel_entry(float* mat, int rows, int cols) {
    long long row_idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (row_idx < rows) {
        reverseRow(&mat[row_idx * cols], cols);
    }
}
