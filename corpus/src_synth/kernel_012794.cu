// task: Sparse matrix-vector multiply (DIA, float, y=A*x, with `__byte_perm` for byte-level manipulation)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   A_data: float* - pointer to diagonal elements of sparse matrix
//         row_offsets: int* - pointer to row offsets in DIA format
//         x: float* - input vector
//         y: float* - output vector
// bounds: A is m x n, x and y are length n vectors
// launch: 1D grid of (n+255)/256 blocks with block size 256 threads

extern "C" __global__ void kernel_entry(float* A_data, int* row_offsets, float* x, float* y) {
    const int m = blockDim.x * blockIdx.x + threadIdx.x;
    if (m >= blockDim.x * gridDim.x) return;

    y[m] = 0.0f; // Removed __syncthreads() here
    for (int i = row_offsets[m]; i < row_offsets[m + 1]; ++i) {
        y[m] += A_data[i] * x[m];
    }
}
