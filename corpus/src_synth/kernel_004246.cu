// task: CSR to COO conversion (int row_indices, int col_indices)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   row_indices: input CSR row indices, col_indices: output COO column indices
// bounds: row_indices is a valid array of length num_nonzeros
// launch: grid-stride loop with 1D block and grid size determined by num_nonzeros

__device__ void csr_to_coo(int* row_indices, int* col_indices, int num_nonzeros) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_nonzeros) {
        int row = row_indices[idx];
        for (int j = 0; j <= row; ++j) {
            if (row_indices[j] == row) {
                col_indices[j] = idx - row_indices[row];
                break;
            }
        }
    }
}

extern "C" __global__ void kernel_entry(int* row_indices, int* col_indices, int num_nonzeros) {
    csr_to_coo(row_indices, col_indices, num_nonzeros);
}
