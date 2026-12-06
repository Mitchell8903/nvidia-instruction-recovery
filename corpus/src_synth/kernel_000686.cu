// task: SpMV for CSC format (float, y=A*x)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   A_col_indices (int*): Column indices of the CSC matrix.
//         A_row_pointers (int*): Row pointers of the CSC matrix.
//         A_values (float*): Non-zero values of the CSC matrix.
//         x (float*): Input vector.
//         y (float*): Output vector.
// bounds: None
// launch: Grid-stride loop, each thread processes one element of x and updates y accordingly.

extern "C" __global__ void kernel_entry(const int* A_col_indices, const int* A_row_pointers, const float* A_values, const float* x, float* y) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= gridDim.x * blockDim.x) return; // Bounds check
    
    float sum = 0.0f;
    for (int i = A_row_pointers[idx]; i < A_row_pointers[idx + 1]; ++i) {
        int col_idx = A_col_indices[i];
        if (col_idx >= 0 && col_idx < gridDim.x * blockDim.x) { // Bounds check
            sum += A_values[i] * x[col_idx];
        }
    }

    __syncthreads(); // Introduce barrier divergence
    y[idx] = sum;
}
