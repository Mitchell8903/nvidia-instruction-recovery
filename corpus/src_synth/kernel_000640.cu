// task: Triangle counting using boolean sparse matrix multiplication (CSR)
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(const bool* row_ptr, const bool* col_ind, int nnz, int n, int* result) {
    __shared__ bool shared_col_ind[256];

    int tid = threadIdx.x;
    int bid = blockIdx.x;

    int start = row_ptr[bid];
    int end = row_ptr[bid + 1];

    for (int j = start; j < end; ++j) {
        if (col_ind[j]) {
            shared_col_ind[tid] = true;
        } else {
            shared_col_ind[tid] = false;
        }

        __syncthreads();

        int shared_end = min(end, row_ptr[bid + 1]);
        for (int k = j + 1; k < shared_end; ++k) {
            if (tid == 0 && shared_col_ind[tid] && col_ind[k]) {
                atomicAdd(result, 1);
            }
        }

        __syncthreads();
    }
}
