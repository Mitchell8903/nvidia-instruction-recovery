// task: Sparse matrix-vector multiply (DIA, float, y=A*x, with load-balanced work distribution among warps)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   A_dia: DIA format sparse matrix (float*), x_vec: input vector (float*), y_vec: output vector (float*)
// bounds: A_dia must have enough space for non-zero elements, x_vec and y_vec must be long enough
// launch: 1 block per row of the sparse matrix

extern "C" __global__ void kernel_entry(const float* A_dia_values, const int* A_dia_indices, const float* x_vec, float* y_vec) {
    const int row = blockIdx.x;
    const int nnz = A_dia_indices[row + 1] - A_dia_indices[row];
    const float* row_start = A_dia_values + A_dia_indices[row];

    __shared__ float x_shared[32]; // Shared memory for x_vec elements
    x_shared[threadIdx.x] = (threadIdx.x < nnz) ? x_vec[row * nnz + threadIdx.x] : 0.0f;

    // Removed the syncthreads here to introduce a race condition
    // __syncthreads();

    float y_local = 0.0f;
    for (int k = 0; k < nnz; ++k) {
        y_local += row_start[k] * x_shared[k];
    }

    if (threadIdx.x == 0) {
        atomicAdd(&y_vec[row], y_local);
    }
}
