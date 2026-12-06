// task: Generate a random sparse matrix for environment connectivity (float, int)
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* d_matrix, int* d_indices, int rows, int cols, int nnz) {
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < rows && col < cols) {
        int index = 0;
        while (index < nnz && d_indices[index] != -1) {
            if (d_indices[index] == row * cols + col) {
                // Removed __syncthreads();
                break;
            }
            ++index;
        }

        if (index == nnz) {
            d_matrix[row * cols + col] = 0.0f; // Initialize non-zero elements to zero
        } else {
            d_matrix[row * cols + col] = __sinf(col); // Example sparse matrix value generation
        }
    }
}
