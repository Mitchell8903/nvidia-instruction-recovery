// task: Fill a sparse matrix with non-zero values (double, atomic writes).
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* row_indices, int* col_indices, double* values, double* matrix, int rows, int cols, int nnz) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nnz) return;

    int i = row_indices[idx];
    int j = col_indices[idx];
    double v = values[idx];

    if (i < 0 || i >= rows || j < 0 || j >= cols) {
        return; // Bounds check
    }

    atomicAdd(&matrix[i * cols + j], v);
}
