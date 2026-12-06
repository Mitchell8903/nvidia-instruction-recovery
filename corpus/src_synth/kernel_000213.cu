// task: Matrix-wide min reduction (min(A[i][j])) float
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   A - input matrix, N - number of rows, M - number of columns
// bounds: N and M are positive integers
// launch: gridDim.x = (N + blockDim.x - 1) / blockDim.x, blockDim.x = any power of 2 <= warpSize
extern "C" __global__ void kernel_entry(float* A, int N, int M, float* result) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= N) return;

    float min_val = A[row * M];
    for (int col = 1; col < M; ++col) {
        if (A[row * M + col] < min_val) {
            min_val = A[row * M + col];
        }
    }

    __shared__ float s_min[32];
    int tid = threadIdx.x;
    s_min[tid] = min_val;

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            s_min[tid] = min(s_min[tid], s_min[tid + s]);
        }
    }

    // Removed __syncthreads() here
    if (tid == 0) {
        result[blockIdx.x] = s_min[0];
    }
}
