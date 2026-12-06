// task: CSR SpMV with explicit L1 cache hint for indices (float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   A_val: CSR values, A_row_ptr: CSR row pointers, A_col_ind: CSR column indices, x: input vector, y: output vector
// bounds: A_val and A_col_ind are of type float, A_row_ptr is of type int, x and y are of type float
// launch: grid stride loop over rows, block size of 256 threads per block

extern "C" __global__ void kernel_entry(float* A_val, int* A_row_ptr, float* A_col_ind, float* x, float* y, int N) {
    __shared__ float s_values[256];
    __shared__ float s_columns[256];

    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= N) return;

    float sum = 0.0f;
    for (int i = A_row_ptr[row]; i < A_row_ptr[row + 1]; ++i) {
        s_values[threadIdx.x] = A_val[i];
        s_columns[threadIdx.x] = __ldca(A_col_ind + i); // Shift write index by +1
        __syncthreads();

        int col_idx = static_cast<int>(s_columns[threadIdx.x]);
        if (col_idx >= N) continue;
        sum += s_values[threadIdx.x] * x[col_idx];
    }

    atomicAdd(y + row, sum);
}
