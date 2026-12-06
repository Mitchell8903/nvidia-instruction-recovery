// task: Matrix fill with constant (A[i][j]=val) int
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   A - output matrix, val - value to fill, rows - number of rows, cols - number of columns
// bounds: rows and cols are positive integers
// launch: gridDim.x * blockDim.x should be at least rows, gridDim.y * blockDim.y should be at least cols
extern "C" __global__ void kernel_entry(int* A, int val, int rows, int cols) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= rows) { // Injected out-of-bounds READ by changing "<" to "<="
        long long offset = idx * cols;
        for (int j = 0; j < cols; ++j) {
            A[offset + j] = val;
        }
    }
}
