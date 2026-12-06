// task: Perform a batched sparse-sparse matrix multiplication for environment graphs (int8, float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   A - sparse matrix in COO format with int8 data
// bounds: A is non-empty, indices are within grid dimensions
// launch: Grid size should match A's batch dimension

__device__ float multiply(int8_t a, int8_t b) {
    return static_cast<float>(a) * static_cast<float>(b);
}

extern "C" __global__ void kernel_entry(
    const int8_t* __restrict__ A_values,
    const int* __restrict__ A_row_indices,
    const int* __restrict__ A_col_indices,
    float* __restrict__ C_values,
    int batch_size,
    int rows,
    int cols) {

    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size * rows * cols) {
        return;
    }

    int batch = idx / (rows * cols);
    int row = (idx - batch * rows * cols) / cols;
    int col = idx % cols;

    float sum = 0.0f;
    for (int k = A_row_indices[batch]; k < A_row_indices[batch + 1]; ++k) {
        if (A_col_indices[k] == col) {
            sum += multiply(A_values[k], static_cast<float>(1)); // Assuming identity matrix for B
        }
    }

    __syncthreads(); // Move the synchronization barrier here to introduce a race

    C_values[idx] = sum;
}
