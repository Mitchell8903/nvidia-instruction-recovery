// task: Column-wise min reduction of int matrix storing row index
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   A pointer to an input int matrix, output array for min indices, dimensions (rows, cols)
// bounds: A is a valid 2D int array with dimensions rows x cols; out has size rows
// launch: Grid-stride loop over rows, block size of at least one thread per row

extern "C" __global__ void kernel_entry(int* A, int* out, int rows, int cols) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;

    int min_val = 2147483647; // INT_MAX
    int min_idx = -1;

    for (int col = 0; col < cols; ++col) {
        int idx = row * cols + col;
        if (A[idx] < min_val) {
            min_val = A[idx];
            min_idx = col;
        }
    }

    // Remove or relocate the syncthreads() to introduce a race condition
    // __syncthreads(); // Original line

    out[row] = min_idx;
}
