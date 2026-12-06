// task: Spectral: Compute unnormalized Laplacian (L=D-A) for float data (sparse)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input_data: input sparse matrix in CSR format, 
//         row_ptr:  row pointers of the CSR format, 
//         col_ind:  column indices of the CSR format, 
//         values:   non-zero values of the CSR format, 
//         output_laplacian: output unnormalized Laplacian matrix
// bounds: input_data and its related arrays have valid values within their allocated memory.
// launch: grid size should be (num_rows + block_size - 1) / block_size, 
//        block size should be a multiple of warp size.

__device__ float compute_degree(int row_index, const int* row_ptr, const float* values) {
    long long start = row_ptr[row_index];
    long long end = row_ptr[row_index + 1];
    float degree = 0.0f;
    for (long long i = start; i < end; ++i) {
        degree += values[i];
    }
    return degree;
}

extern "C" __global__ void kernel_entry(const float* input_data, const int* row_ptr, const int* col_ind, 
                                        const float* values, float* output_laplacian, int num_rows, int num_cols) {
    int row_index = blockIdx.x * blockDim.x + threadIdx.x;
    if (row_index >= num_rows) return;

    __shared__ float shared_degree;
    shared_degree = compute_degree(row_index, row_ptr, values);
    __syncthreads();

    long long start = row_ptr[row_index];
    long long end = row_ptr[row_index + 1];
    for (long long i = start; i < end; ++i) {
        int col_index = col_ind[i];
        if (col_index == row_index) continue;
        atomicAdd(&output_laplacian[col_index], input_data[i]);
    }
    
    // Introduce barrier divergence
    if (threadIdx.x % 2 == 0) {
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        output_laplacian[row_index] -= shared_degree;
    }
}
