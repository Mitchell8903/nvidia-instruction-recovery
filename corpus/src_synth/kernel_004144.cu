// task: Graph Transposition (CSR to CSC) for long long vertex IDs
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   src_csr_val: values of the CSR matrix
//         src_csr_row_ind: row indices of the CSR matrix
//         src_csr_col_ind: column indices of the CSR matrix
//         dst_csc_val: values of the CSC matrix (output)
//         dst_csc_col_ind: column indices of the CSC matrix (output)
//         dst_csc_row_ptr: row pointers of the CSC matrix (output)
// bounds: src_csr_val, src_csr_row_ind, src_csr_col_ind have the same length
// launch: Grid size should be at least max(src_csr_row_ind) + 1
extern "C" __global__ void kernel_entry(
    const long long* src_csr_val,
    const long long* src_csr_row_ind,
    const int* src_csr_col_ind,
    long long* dst_csc_val,
    int* dst_csc_col_ind,
    long long* dst_csc_row_ptr) {
    
    long long row_id = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (row_id >= gridDim.x * blockDim.x) return;

    // Find the first index of the current row in src_csr
    int start_idx = -1;
    for (int i = 0; i < src_csr_row_ind[row_id]; ++i) {
        if (src_csr_col_ind[i] == row_id) {
            start_idx = i;
            break;
        }
    }

    // Find the last index of the current row in src_csr
    int end_idx = -1;
    for (int i = src_csr_row_ind[row_id]; i < src_csr_row_ind[row_id + 1]; ++i) {
        if (src_csr_col_ind[i] == row_id) {
            end_idx = i;
        }
    }

    // Transpose the current row
    int num_nonzeros = end_idx - start_idx + 1;
    for (int i = start_idx; i <= end_idx; ++i) {
        dst_csc_row_ptr[row_id * num_nonzeros + (i - start_idx)] = src_csr_val[i];
        dst_csc_col_ind[row_id * num_nonzeros + (i - start_idx)] = src_csr_col_ind[i];
    }

    // Update the row pointer for the next iteration
    if (threadIdx.x == 0) {
        __syncthreads(); // Add synchronization barrier here
        dst_csc_row_ptr[(row_id + 1) * num_nonzeros] = end_idx - start_idx + 1;
    }
}
