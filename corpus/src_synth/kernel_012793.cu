// task: Sparse matrix-vector multiply (ELL, float, y=A*x, with fixed-size allocation for each row's workspace)
// injection_type: safe

#include <cuda_runtime.h>

// args:   A_values: ELL sparse matrix values, A_indices: ELL sparse matrix column indices, x_vector: input vector, y_vector: output vector, num_rows: number of rows in the matrix, row_ptrs: pointers to the start of each row's data
// bounds: A_values and A_indices have the same length, x_vector and y_vector are at least as long as num_rows, row_ptrs is a valid pointer with num_rows+1 elements
// launch: gridDim.x * blockDim.x >= num_rows

extern "C" __global__ void kernel_entry(float* A_values, int* A_indices, float* x_vector, float* y_vector, int num_rows, const long long* row_ptrs) {
    __shared__ float local_y;
    int row = blockIdx.x;

    if (row >= num_rows) return;

    local_y = 0.0f;
    for (int i = row_ptrs[row]; i < row_ptrs[row + 1]; ++i) {
        int col = A_indices[i];
        float value = A_values[i];
        local_y += value * x_vector[col];
    }

    __syncthreads();
    if (threadIdx.x == 0) y_vector[row] = local_y;
}
