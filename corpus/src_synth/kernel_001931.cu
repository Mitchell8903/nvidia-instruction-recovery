// task: Broadcast a vector to a 2D matrix (duplicate row) for float32
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   vec - input vector of size N, mat - output 2D matrix of size MxN, M - number of rows in output matrix, N - number of columns in output matrix
// bounds: M > 0, N > 0, vec must be at least N elements long, mat must have enough space for M*N elements
// launch: grid stride loop with 1D block and 1D grid

extern "C" __global__ void kernel_entry(float* vec, float* mat, int M, int N) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < M) {
        for (int col = 0; col <= N; ++col) { // Introduce out-of-bounds write
            mat[row * N + col] = vec[col];
        }
    }
}
