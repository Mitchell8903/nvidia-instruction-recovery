// task: Sparse matrix fill-in reduction using approximate minimum degree ordering (symbolic, int)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   A: input sparse matrix in CSR format (int*), nnz: number of non-zero elements (int)
// bounds: A is valid for all positive grid/block sizes
// launch: grid-stride loop, explicit bounds checks, minimal shared memory

__device__ void compute_fill_in(int* row_ptr, int* col_idx, int* fill_in, int row) {
    __shared__ int s_row_ptr[256];
    __shared__ int s_col_idx[256];

    int tid = threadIdx.x;
    s_row_ptr[tid] = 0;
    s_col_idx[tid] = -1;

    if (tid < row_ptr[row + 1] - row_ptr[row]) {
        s_col_idx[tid] = col_idx[row_ptr[row] + tid];
    }
    __syncthreads();

    if (tid % 2 == 0) { // Divergent threads here
        for (int i = 1; i <= s_row_ptr[255]; ++i) {
            if (s_col_idx[i] < 0) break;
            fill_in[s_col_idx[i]] += 1;
        }
    }
}

extern "C" __global__ void kernel_entry(int* A, int nnz, int* fill_in, int n) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= n) return;

    compute_fill_in(A, A + n, fill_in, row);
}
