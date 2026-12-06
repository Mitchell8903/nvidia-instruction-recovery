// task: Sparse matrix factorization step (e.g., one step of LU decomposition, fill-in calculation) (float, COO)
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* x_val, int* x_row, int* x_col, float* y_val, int nz) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nz) return;

    int row = x_row[idx];
    int col = x_col[idx];
    float val = x_val[idx];

    // Ensure bounds are checked
    if (row >= gridDim.x || col >= blockDim.x) return;

    y_val[row * blockDim.x + col] = val;  // Injected non-atomic write instead of atomicAdd
}
