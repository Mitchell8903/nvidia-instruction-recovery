// task: Gather specific rows from a matrix into a new matrix
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   mat (input matrix), indices (array of row indices to gather), out (output matrix)
// bounds: mat is mxn, indices has length k, 0 <= indices[i] < m, out is kxn
// launch: gridDim.x * blockDim.x >= k

extern "C" __global__ void kernel_entry(const float* mat, const int* indices, float* out) {
    int k = indices[gridDim.x * blockDim.x + blockIdx.x];
    if (k < 0 || k >= gridDim.x * blockDim.x) return;

    int m = blockDim.y;
    int n = blockDim.z;
    int row = indices[k] * n;
    int dstRow = k * n;

    for (int col = 0; col < n; ++col) {
        if (threadIdx.x == 0) { __syncthreads(); }
        out[dstRow + col] = mat[row + col];
    }
}
