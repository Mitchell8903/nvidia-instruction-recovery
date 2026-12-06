// task: CSR SpMV using texture memory for vector x (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   csr_row_ptr[long long], csr_col_idx[int], csr_val[float], x[float*], y[float*]
// bounds: csr_row_ptr, csr_col_idx, csr_val indices are within valid ranges; x and y are aligned
// launch: grid-stride loop over rows

extern "C" __global__ void kernel_entry(long long* csr_row_ptr, int* csr_col_idx, float* csr_val, float* x, float* y) {
    extern __shared__ float s_data[];

    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= gridDim.x * blockDim.x) return;

    long long row_start = csr_row_ptr[row];
    long long row_end = csr_row_ptr[row + 1];

    s_data[threadIdx.x] = 0.0f;
    // Removed __syncthreads() to introduce RAW race

    for (long long k = row_start; k < row_end; ++k) {
        int col = csr_col_idx[k];
        float val = csr_val[k];
        atomicAdd(&s_data[col], val * x[row]);
    }
    // Moved __syncthreads() before the read phase
    __syncthreads();

    if (threadIdx.x == 0) {
        y[row] = s_data[0];
    }
}
