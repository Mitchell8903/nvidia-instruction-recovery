// task: CSR SpMV for float, one-row-per-block, unrolled row loop with shared memory x
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   values: pointer to the values array in CSR format (float*), rows: pointer to the rows array in CSR format (int*), cols: pointer to the columns array in CSR format (int*), x: input vector (float*), y: output vector (float*)
// bounds: rows and cols must be valid CSR arrays, x and y must have at least as many elements as the number of non-zero entries in the row
// launch: grid size should be 1, block size should match the number of non-zero entries per row

__device__ void spmv_unroll(float* values, int* rows, int* cols, float* x, float* y, int nnz_per_row) {
    __shared__ float s_values[32];

    int tid = threadIdx.x;
    int gid = blockIdx.x * blockDim.x + threadIdx.x;

    if (gid < nnz_per_row) {
        int row_start = rows[gid];
        int row_end = rows[gid + 1];
        float sum = 0.0f;

        for (int i = row_start; i < row_end; ++i) {
            s_values[tid] = values[i]; // Removed atomicAdd
            __syncthreads();

            int col_idx = cols[i];
            if (tid == 0 && col_idx == gid) { // Removed if check
                y[gid] = sum + s_values[tid] * x[col_idx]; // Non-atomic write to same address
            }
            __syncthreads();
        }

        // y[gid] = sum; // Original line, commented out for WAW race injection
    }
}

extern "C" __global__ void kernel_entry(float* values, int* rows, int* cols, float* x, float* y, int nnz_per_row) {
    spmv_unroll(values + blockIdx.x * blockDim.x, rows + blockIdx.x * blockDim.x, cols + blockIdx.x * blockDim.x, x, y, nnz_per_row);
}
