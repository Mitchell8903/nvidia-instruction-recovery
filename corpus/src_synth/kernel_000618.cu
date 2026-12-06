// task: Sparse matrix transpose from COO to COO sorted by row (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   src_coo_indices: [row, col] indices of the source COO matrix (int*), src_coo_values: values of the source COO matrix (float*), dst_coo_indices: output row indices (int*), dst_coo_values: output values (float*), nnz: number of non-zero elements (int)
// bounds: src_coo_indices and src_coo_values must be valid for indices [0, nnz-1], dst_coo_indices and dst_coo_values must be allocated with sufficient space
// launch: gridDim.x * blockDim.x should be at least nnz

__device__ void swap(float& a, float& b) {
    float temp = a;
    a = b;
    b = temp;
}

extern "C" __global__ void kernel_entry(int* src_coo_indices, float* src_coo_values, int* dst_coo_indices, float* dst_coo_values, int nnz) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= nnz) {
        return;
    }

    int row = src_coo_indices[idx];
    int col = src_coo_indices[idx + nnz]; // Assuming the second part of indices array contains column values

    dst_coo_values[row] = src_coo_values[idx]; // Remove the sync barrier
    __syncthreads();
    
    dst_coo_indices[row] = col;
}
