// task: Block-wise application of a 2x2 gate (complex<float>, shared memory tiling)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   A[0]: input matrix data (float), A[1]: output matrix data (float), N: size of matrix
// bounds: N must be a multiple of 32
// launch: gridDim.x * blockDim.x == N, gridDim.y * blockDim.y == N
extern "C" __global__ void kernel_entry(float* A, float* B, int N) {
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row >= N || col >= N) return;

    __shared__ float s_A[32][32];
    __shared__ float s_B[32][32];

    // Load data into shared memory
    s_A[threadIdx.y][threadIdx.x] = A[row * N + col];
    // Removed __syncthreads()

    float result = 0.0f;
    for (int i = 0; i < 2; ++i) {
        for (int j = 0; j < 2; ++j) {
            result += s_A[i][j] * s_B[i][j];
        }
    }

    // Write result back to global memory
    B[row * N + col] = result;
}
