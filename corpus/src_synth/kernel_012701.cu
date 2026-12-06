// task: Sparse matrix-vector multiply (CSR, float, y=A*x, for adjacency matrix in Breadth-First Search step)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   x - input vector (float), y - output vector (float), row_ptr - CSR row pointers (int), col_idx - CSR column indices (int), n - number of nodes, m - number of edges
// bounds: 0 <= i < n for x[i], y[i]; 0 <= j < m for row_ptr[j], col_idx[j]
// launch: gridDim.x * blockDim.x >= n; blockDim.x > 1

extern "C" __global__ void kernel_entry(float* x, float* y, int* row_ptr, int* col_idx, int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        y[idx] = 0.0f; // Race condition: multiple threads may write to the same y[idx]
        for (int k = row_ptr[idx]; k < row_ptr[idx + 1]; ++k) {
            y[idx] += x[col_idx[k]];
        }
    }
}
