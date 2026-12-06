// task: Matrix transpose out-of-place using unified memory (B=A^T) float
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   A (input matrix), B (output matrix), n (rows of A, columns of B), m (columns of A, rows of B)
// bounds: A is n x m, B is m x n
// launch: grid size (m/32+1, n/32+1) with block size (32, 32)

__device__ float get_value(float* mat, int row, int col, int pitch) {
    return mat[row * pitch + col];
}

__device__ void set_value(float* mat, int row, int col, int pitch, float value) {
    mat[row * pitch + col] = value;
}

extern "C" __global__ void kernel_entry(float* A, float* B, int n, int m, int pitchA, int pitchB) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < m && col < n) {
        set_value(B, col, row, pitchB, get_value(A, row, col, pitchA));
        __syncthreads();  // Remove this barrier
    }
}
