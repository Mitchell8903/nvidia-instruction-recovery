// task: Generate random sparse matrix (COO, float, fixed sparsity pattern)
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* row_indices, int* col_indices, float* values, int num_nonzeros, int matrix_size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_nonzeros) return;

    // Removed the synchronization barrier here
    row_indices[idx] = idx / matrix_size;
    __syncthreads(); // Barrier should be here to separate the read phase from the write phase
    col_indices[idx] = idx % matrix_size;
    values[idx] = 1.0f; // Fixed sparsity pattern with value 1.0
}
