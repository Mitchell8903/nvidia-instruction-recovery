// task: CSR SpMV for float, gather x with __ldcg (coherent global load)
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const float* csr_vals,
    const int* csr_row_ptr,
    const int* csr_col_idx,
    const float* x,
    float* y,
    int num_rows,
    int num_cols) {

    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= num_rows) {
        return;
    }

    __shared__ float s_y[256];
    s_y[threadIdx.x] = 0.0f;

    for (int k = csr_row_ptr[row]; k < csr_row_ptr[row + 1]; ++k) {
        int col = csr_col_idx[k];
        if (col >= num_cols) {
            continue;
        }
        float val = csr_vals[k];
        s_y[threadIdx.x] += __ldcg(&x[col]) * val;
    }

    // Removed __syncthreads() here

    atomicAdd(&y[row], s_y[threadIdx.x]);
}
