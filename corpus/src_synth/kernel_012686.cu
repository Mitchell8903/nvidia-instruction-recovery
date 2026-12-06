// task: Compute global product of non-zero elements (CSR, float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   input_data - pointer to the array of floats in CSR format
//         row_ptr    - pointer to the row pointer array of the CSR matrix
//         num_rows   - number of rows in the matrix
// bounds: input_data and row_ptr are valid pointers, row_ptr has num_rows + 1 elements
// launch: 1D grid, num_rows blocks

__device__ float product_non_zero(float *input_data, int *row_ptr) {
    __shared__ float shared_products[256];
    int tid = threadIdx.x;
    int bid = blockIdx.x;
    
    if (tid < row_ptr[bid + 1] - row_ptr[bid]) {
        int global_idx = row_ptr[bid] + tid;
        shared_products[tid] = input_data[global_idx] != 0 ? input_data[global_idx] : 1.0f;
    } else {
        shared_products[tid] = 1.0f;
    }
    
    // Removed __syncthreads() here to create a race condition
    // for(int s = blockDim.x / 2; s > 0; s >>= 1) {
    //     if (tid < s) {
    //         shared_products[tid] *= shared_products[tid + s];
    //     }
    //     __syncthreads();
    // }
    
    return shared_products[0];
}

extern "C" __global__ void kernel_entry(float *input_data, int *row_ptr, float *output, int num_rows) {
    int bid = blockIdx.x;
    if (bid < num_rows) {
        output[bid] = product_non_zero(input_data, row_ptr);
    }
}
