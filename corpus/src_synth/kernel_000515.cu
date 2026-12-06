// task: CSR SpMV for float, one-row-per-block strategy with shared memory x
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* csr_val, int* csr_row_ptr, int* csr_col_idx, float* x, float* y, int rows) {
    long long row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;

    extern __shared__ float shared_x[];

    // Load x into shared memory
    shared_x[threadIdx.x] = x[row];
    __syncthreads();

    float y_val = 0.0f;
    for (int j = csr_row_ptr[row]; j <= csr_row_ptr[row + 1]; ++j) { // OOB READ vulnerability introduced here
        int col = csr_col_idx[j];
        y_val += shared_x[col] * csr_val[j];
    }
    __syncthreads();

    // Write result back to global memory
    y[row] = y_val;
}
