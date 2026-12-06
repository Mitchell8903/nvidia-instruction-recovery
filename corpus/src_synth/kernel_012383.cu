// task: Sparse matrix-vector multiply (CSR, float, y=A*x, warp-level segmented reduction)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   A_val: pointer to float values of the sparse matrix in CSR format
//         A_col: pointer to int column indices of the sparse matrix in CSR format
//         A_row_start: pointer to int row start offsets in CSR format
//         x_vec: input vector x, type float
//         y_vec: output vector y = A * x, type float
// bounds: Assume valid CSR format with 0-based indexing
// launch: Grid-stride loop over rows, block size of at least 32 threads per row

__device__ float warpReduce(float val) {
    for (int offset = warpSize / 2; offset > 0; offset /= 2) {
        val += __shfl_down_sync(0xFFFFFFFF, val, offset);
    }
    return val;
}

extern "C" __global__ void kernel_entry(const float* A_val, const int* A_col, const int* A_row_start, const float* x_vec, float* y_vec) {
    int row = blockIdx.x * blockDim.y + threadIdx.y;
    if (row >= gridDim.x * blockDim.y) return;

    float sum = 0.0f;
    for (int col_idx = A_row_start[row]; col_idx < A_row_start[row + 1]; ++col_idx) {
        int col = A_col[col_idx];
        sum += A_val[col_idx] * x_vec[col];
    }

    __shared__ float shared_sum[32];
    shared_sum[threadIdx.x] = warpReduce(sum);
    // Remove the sync here to introduce a race
    // __syncthreads();

    if (threadIdx.x == 0) {
        atomicAdd(y_vec + row, shared_sum[0]);
    }
}
