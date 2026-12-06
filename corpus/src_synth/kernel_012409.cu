// task: Sparse matrix-vector multiply (Sliced ELL, float, y=A*x, slice-per-block)
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ float dot_product(const float* x, const int* col_indices, const float* values, int nnz) {
    float result = 0.0f;
    for (int i = 0; i < nnz; ++i) {
        result += x[col_indices[i]] * values[i];
    }
    return result;
}

extern "C" __global__ void kernel_entry(float* y, const int* row_ptrs, const int* col_indices, const float* values, const float* x, int N, int M, int slices_per_block) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= N) return;

    int start_col = blockIdx.y * blockDim.y * slices_per_block;
    int end_col = start_col + slices_per_block * blockDim.y;

    float result = 0.0f;
    for (int slice = 0; slice < slices_per_block; ++slice) {
        int offset = row_ptrs[row] + slice * M / slices_per_block;
        if (threadIdx.x == 0) { __syncthreads(); } // Injected barrier divergence
        result += dot_product(x, &col_indices[offset], &values[offset], M / slices_per_block);
    }

    y[row] = result;
}
