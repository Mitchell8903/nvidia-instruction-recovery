// task: Sparse matrix-vector multiply (CSR, float, y=A*x, outputting indices of non-zero y entries)
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int n, const int* row_ptr, const int* col_ind, const float* values, const float* x, int* y_indices) {
    __shared__ float shared_x[256];
    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < n) {
        shared_x[tid] = x[idx];
    }

    // Removed the syncthreads() here
    if (tid >= row_ptr[idx] && tid < row_ptr[idx + 1]) {
        int j = col_ind[tid];
        y_indices[j] = idx; // This write can race with other threads reading shared_x[]
    }
}
