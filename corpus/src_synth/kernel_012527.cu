// task: Sparse matrix-vector multiply (CSR, int32_t, y=A*x)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   A_val - values array of CSR matrix
//         A_col - column index array of CSR matrix
//         A_row - row pointer array of CSR matrix
//         x     - input vector
//         y     - output vector
// bounds: A is a valid CSR matrix with non-negative indices and dimensions
// launch: 1D block size, grid stride loop over rows

__device__ __forceinline__ float load_or_zero(const int* ptr, const int idx) {
    return (idx >= 0 && idx < *ptr) ? __ldca(ptr + 1 + idx) : 0.0f;
}

extern "C" __global__ void kernel_entry(
    const int* A_val,
    const int* A_col,
    const int* A_row,
    const float* x,
    float* y
) {
    long long row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= gridDim.x * blockDim.x) return;

    // Remove the conditional check to allow multiple threads to write to the same address
    y[row] = 0.0f;  // Non-atomic write

    float sum = 0.0f;
    for (int j = A_row[row]; j < A_row[row + 1]; ++j) {
        sum += load_or_zero(A_val, j) * x[A_col[j]];
    }
    y[row] += sum;  // Non-atomic write
}
