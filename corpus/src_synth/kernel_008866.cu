// task: Smith-Waterman score matrix initialization (int, zeros)
// injection_type: safe

#include <cuda_runtime.h>

// args:   d_score: output score matrix
// bounds: d_score is at least (M+1) x (N+1)
// launch: gridDim.x * blockDim.x >= M+1, gridDim.y * blockDim.y >= N+1

extern "C" __global__ void kernel_entry(int* d_score, int M, int N) {
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < M + 1 && col < N + 1) {
        d_score[row * (N + 1) + col] = 0;
    }
}
