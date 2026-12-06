// task: Sparse matrix in-place element-wise sign function (CSR, float, A = sign(A))
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   A - input/output CSR matrix, n - number of rows/columns, nnz - number of non-zero elements
// bounds: n > 0, nnz <= n*n
// launch: (n+255)/256, 1, 1

extern "C" __global__ void kernel_entry(float* A, int n, int nnz) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nnz) return;

    // Calculate row and column indices
    int row = -1;
    for (int i = 0; i < n; ++i) {
        if (A[i] > idx) {
            row = i;
            break;
        }
    }

    if (row == -1) return; // Element is not in the matrix

    // Calculate local index within the row
    int col = idx - A[row];

    // Apply sign function
    float value = A[col * n + row];
    A[col * n + row] = value < 0 ? -1.0f : (value > 0 ? 1.0f : 0.0f);
}
