// task: Sparse matrix-vector product for FEM (COO format, float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   A: COO matrix (row_idx, col_idx, val), x: input vector, y: output vector
// bounds: row_idx and col_idx are within [0, num_rows * num_cols], val is non-zero for valid entries
// launch: gridDim.x * blockDim.x >= num_rows

extern "C" __global__ void kernel_entry(int* row_idx, int* col_idx, float* val, const float* x, float* y, int num_rows) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_rows) {
        y[idx] = 0.0f; // Original line
        for (int i = row_idx[idx]; i < row_idx[idx + 1]; ++i) {
            y[idx] += val[i] * x[col_idx[i]]; // Read happens before write here
            __syncthreads(); // Missing barrier to ensure all reads are completed before any writes
        }
    }
}
