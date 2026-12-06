// task: Sparse matrix-vector multiply (CSR, float, y=A*x, with `__double2` for double-precision complex numbers)
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* row_ptr, int* col_idx, float* values, float* x, float* y, int num_rows) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= num_rows) return;

    __shared__ float shared_values[256];
    int tid = threadIdx.x;
    int shared_index = tid;
    float result = 0.0f;

    for (int i = row_ptr[row]; i < row_ptr[row + 1]; ++i) {
        if (tid == col_idx[i]) { // Swap read and write order
            shared_values[shared_index] = values[i];
        } else {
            shared_values[shared_index] = 0.0f; // Initialize to avoid undefined behavior
        }
        __syncthreads();

        result += shared_values[shared_index] * x[col_idx[i]];
        __syncthreads();
    }

    atomicAdd(&y[row], result);
}
