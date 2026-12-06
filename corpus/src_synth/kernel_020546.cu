// task: Initialize a dense matrix block to zeros, single precision.
// injection_type: safe

#include <cuda_runtime.h>

// args:   M - number of rows in the matrix, N - number of columns in the matrix, ptr - pointer to the matrix data (float*)
// bounds: M and N are non-negative integers, ptr points to a valid float array of size M * N
// launch: threads per block should be at least 32x32

extern "C" __global__ void kernel_entry(int M, int N, float* ptr) {
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;

    // bounds check
    if (row < M && col < N) {
        ptr[row * N + col] = 0.0f;
    }
}
