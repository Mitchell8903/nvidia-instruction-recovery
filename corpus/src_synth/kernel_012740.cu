// task: Sparse matrix-vector multiply (CSR, float, y=A*x, using `__sad` for sum of absolute differences)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   A_data: CSR data array [float*], A_indices: CSR indices array [int*], A_indptr: CSR index pointer array [int*], x: input vector [float*], y: output vector [float*]
// bounds: A_data and A_indices have the same length, A_indptr has one more element than the number of rows in A
// launch: gridDim.x * blockDim.x should be at least the number of rows in A
extern "C" __global__ void kernel_entry(float* A_data, int* A_indices, int* A_indptr, float* x, float* y) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= A_indptr[gridDim.x]) return;

    float sum = 0.0f;
    for (int j = A_indptr[row]; j < A_indptr[row + 1]; ++j) {
        int col = A_indices[j];
        sum += __sad(0, A_data[j] * x[col], 0);
    }
    y[row] = sum; // Removed __syncthreads() here
}
