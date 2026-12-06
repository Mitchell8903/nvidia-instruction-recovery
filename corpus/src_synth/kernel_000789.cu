// task: COO SpMV for float, with thread block processing only a fixed number of non-zeros (static partitioning)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   row_ptr[long long]: Row pointer array for COO format
//         col_ind[long long]: Column index array for COO format
//         values[float*]: Value array for COO format
//         x[float*]: Input vector
//         y[float*]: Output vector
// bounds: row_ptr and col_ind indices are within the bounds of the matrix
// launch: block size is static, each thread processes a fixed number of non-zeros
extern "C" __global__ void kernel_entry(long long *row_ptr, long long *col_ind, float *values, float *x, float *y) {
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    int nnz_per_thread = 10; // Fixed number of non-zeros per thread

    for (int i = 0; i < nnz_per_thread; ++i) {
        int nz_idx = i * blockDim.x + tid;
        if (nz_idx >= row_ptr[blockIdx.x] && nz_idx <= row_ptr[blockIdx.x + 1]) { // Out-of-bounds read
            int j = col_ind[nz_idx];
            atomicAdd(&y[j], values[nz_idx] * x[tid]);
        }
    }
}
