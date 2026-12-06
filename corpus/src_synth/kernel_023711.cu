// task: Sparse matrix-vector product for FEM (ELL format, float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   mat_data - pointer to ELL matrix data
//         row_ptr  - pointer to ELL row pointers
//         col_idx  - pointer to ELL column indices
//         x        - input vector
//         y        - output vector
// bounds: gridDim.x * blockDim.x >= number of rows in the matrix
// launch: (number of rows, 1)
extern "C" __global__ void kernel_entry(float* mat_data, int* row_ptr, int* col_idx, float* x, float* y) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < row_ptr[gridDim.x]) {
        y[idx] = 0.0f;
        for (int j = row_ptr[idx]; j < row_ptr[idx + 1]; ++j) {
            int col = col_idx[j];
            y[idx] += mat_data[j] * x[col];
        }
    }

    // Injected barrier divergence
    if (threadIdx.x % 2 == 0) { __syncthreads(); }
}
