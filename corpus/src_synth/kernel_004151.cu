// task: Convert COO edge list to CSR format (int)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   in_row_ptr: input COO row pointer, in_col_ind: input COO column indices, out_col_ind: output CSR column indices, out_row_ptr: output CSR row pointer, nnz: number of non-zero elements
// bounds: in_row_ptr and in_col_ind are valid for [0, nnz], out_col_ind and out_row_ptr have enough space for nnz elements
// launch: gridDim.x * blockDim.x >= nnz

extern "C" __global__ void kernel_entry(int* in_row_ptr, int* in_col_ind, int* out_col_ind, int* out_row_ptr, int nnz) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < nnz) {
        int row = in_row_ptr[idx];
        atomicAdd(&out_row_ptr[row], 1);
        // Removed __syncthreads()
        out_col_ind[atomicExch(&out_row_ptr[row], out_row_ptr[row] - 1)] = in_col_ind[idx];
    }
}
