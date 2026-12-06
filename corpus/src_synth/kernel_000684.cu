// task: Analyze CSR matrix for block structure (int)
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ int get_block_id(int row_idx, int rows_per_block) {
    return row_idx / rows_per_block;
}

extern "C" __global__ void kernel_entry(
    const int* csr_row_ptr,
    const int* csr_col_ind,
    const int* input_data,
    int* output_blocks,
    int num_rows,
    int rows_per_block
) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (row < num_rows) {
        int start = csr_row_ptr[row];
        int end = csr_row_ptr[row + 1];
        
        for (int i = start; i < end; ++i) {
            int block_id = get_block_id(csr_col_ind[i], rows_per_block);
            // WAW data race introduced here: atomicAdd replaced with non-atomic write
            output_blocks[block_id] = input_data[row]; 
        }
    }
}
