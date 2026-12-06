// task: Fast Decoupled Load Flow B' matrix element update (float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   float *B: output matrix, int rows: number of rows in B, int cols: number of columns in B, const float *data: input data, const int *indices: row indices, const int *cols_indices: column indices, int n_elements: number of elements to process
// bounds: rows > 0, cols > 0, n_elements > 0, indices[i] < rows, cols_indices[i] < cols for all i = 0..n_elements-1
// launch: B is allocated with sufficient size, data and indices are valid pointers

extern "C" __global__ void kernel_entry(float *B, int rows, int cols, const float *data, const int *indices, const int *cols_indices, int n_elements) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;

    for (int i = 0; i < n_elements; ++i) {
        int idx = indices[i] * cols + cols_indices[i];
        if (idx == row) {
            B[idx + 1] += data[i]; // Out-of-bounds write: idx + 1
        }
    }

    __syncthreads();
}
