// task: Sparse matrix row vector-dot product, reducing each row of A with x (CSR, float, output a dense vector)
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(const float* A_data, const int* A_indices, const int* A_offsets, const float* x, float* y) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= gridDim.x * blockDim.x) return;

    int num_cols = A_offsets[row + 1] - A_offsets[row];
    float sum = 0.0f;

    for (int col_idx = A_offsets[row]; col_idx < A_offsets[row + 1]; ++col_idx) {
        int col = A_indices[col_idx];
        if (col >= num_cols) continue; // Bounds check
        sum += A_data[col_idx] * x[col];
    }

    // Introduce race condition by removing the syncthreads after the read phase
    // y[row] = sum;
}
