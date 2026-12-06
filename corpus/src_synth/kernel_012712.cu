// task: Sparse matrix-vector multiply (CSR, float, y=A*x, with explicit prefetch from unified memory)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   y - output vector, x - input vector, Adata - matrix data, Ap - row pointers, Ai - column indices, n - size of vectors
// bounds: 0 <= i < n for all accesses to x and y
// launch: gridDim.x * blockDim.x >= n

extern "C" __global__ void kernel_entry(float* y, float* x, const float* Adata, const int* Ap, const int* Ai, int n) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= n) return;

    y[row] = 0.0f; // Removed atomicAdd to introduce WAW race
    for (int j = Ap[row]; j < Ap[row + 1]; ++j) {
        int col = Ai[j];
        if (col == row) {
            y[row] += Adata[j] * x[col]; // Non-atomic write instead of atomicAdd
        }
    }
}
