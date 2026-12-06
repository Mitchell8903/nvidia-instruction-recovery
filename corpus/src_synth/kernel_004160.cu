// task: Merge two CSR graphs (int)
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ int safe_add(int a, int b) {
    return a + b;
}

extern "C" __global__ void kernel_entry(
    const int* h1_row_ptr,
    const int* h1_col_ind,
    const int h1_nnz,
    const int* h2_row_ptr,
    const int* h2_col_ind,
    const int h2_nnz,
    int* h_out_row_ptr,
    int* h_out_col_ind
) {
    extern __shared__ int s_row_data[];

    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= safe_add(h1_nnz, h2_nnz)) return;

    if (threadIdx.x < h1_nnz && row == h1_row_ptr[threadIdx.x]) {
        s_row_data[threadIdx.x] = h1_col_ind[threadIdx.x];
    } else if (threadIdx.x < h2_nnz && row == h2_row_ptr[threadIdx.x]) {
        s_row_data[threadIdx.x] = h2_col_ind[threadIdx.x] + h1_nnz;
    } else {
        s_row_data[threadIdx.x] = -1; // Invalid value
    }

    if (row < safe_add(h1_nnz, h2_nnz)) {
        h_out_row_ptr[row] = row;
        h_out_col_ind[row] = s_row_data[threadIdx.x];
    }
}
