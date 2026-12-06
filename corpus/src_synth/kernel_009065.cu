// task: Global alignment score matrix calculation with weighted penalties (int, custom lookup, DNA)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   A[rows, cols]: input matrix A, B[rows, cols]: input matrix B, weights[int]: lookup table for penalties
// bounds: rows > 0, cols > 0, weights contains valid penalty values
// launch: gridDim.x = (cols + blockDim.x - 1) / blockDim.x, gridDim.y = (rows + blockDim.y - 1) / blockDim.y

extern "C" __global__ void kernel_entry(int* A, int* B, int* weights, int rows, int cols, int* result) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row >= rows || col >= cols) return;

    __shared__ int cache[16][16];

    int score = 0;
    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            int aIdx = row + i;
            int bIdx = col + j;

            if (aIdx >= 0 && aIdx < rows && bIdx >= 0 && bIdx < cols) {
                score += weights[A[aIdx * cols + bIdx]];
            }
        }
    }

    // Introduce barrier divergence
    if (threadIdx.x % 2 == 0) { __syncthreads(); }

    result[row * cols + col] = score;
}
