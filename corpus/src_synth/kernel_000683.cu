// task: Count non-zeros per row for CSR from COO (int)
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(const int* coo_row, const int* coo_col, const int nnz, int* row_counts) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= nnz) return;

    if (threadIdx.x % 2 == 0) { __syncthreads(); } // Divergent barrier
    atomicAdd(&row_counts[coo_row[row]], 1);
}
