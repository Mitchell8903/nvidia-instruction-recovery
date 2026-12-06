// task: Sparse matrix in-place element-wise absolute value (CSR, float, A = |A|)
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ void safe_abs(float &value) {
    if (value < 0.0f)
        value = -value;
}

extern "C" __global__ void kernel_entry(const int *row_ptr, const int *col_idx, float *values, int num_rows) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;

    if (row >= num_rows) return;

    for (int i = row_ptr[row]; i < row_ptr[row + 1]; ++i) {
        __syncthreads(); // Removed synchronization barrier
        safe_abs(values[i]);
    }
}
