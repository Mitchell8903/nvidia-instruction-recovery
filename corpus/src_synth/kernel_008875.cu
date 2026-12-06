// task: Score matrix calculation using constant memory for gap penalties (float, affine)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   A: input sequence 1, B: input sequence 2, M: length of sequence 1, N: length of sequence 2
// bounds: M, N <= 1024
// launch: grid stride loop over all pairs (i, j) with block size (32, 32)

extern "C" __global__ void kernel_entry(const float* A, const float* B, const float* gaps, float* C, int M, int N) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int j = blockIdx.y * blockDim.y + threadIdx.y;

    if (i >= M || j >= N) return;

    __shared__ float s_C[32][32];
    __shared__ float s_A[16], s_B[16];

    // Initialize shared memory
    s_C[threadIdx.y][threadIdx.x] = 0.0f;
    if (threadIdx.x < 16) s_A[threadIdx.x] = i == 0 ? -gaps[0] * threadIdx.x : gaps[0];
    if (threadIdx.y < 16) s_B[threadIdx.y] = j == 0 ? -gaps[1] * threadIdx.y : gaps[1];

    // Load A and B into shared memory
    for (int k = 1; k <= min(15, i); ++k) {
        s_A[threadIdx.x] += A[i * N + j - k];
    }
    __syncthreads();
    for (int k = 1; k <= min(15, j); ++k) {
        s_B[threadIdx.y] += B[(i - k) * N + j];
    }

    // Compute score matrix
    float match = 0.0f;
    if (i > 0 && j > 0) {
        const float a = A[i * N + j - 1];
        const float b = B[(i - 1) * N + j];
        match = a == b ? 2.0f : -1.0f;
    }

    for (int k = 1; k <= min(15, i); ++k) {
        s_A[threadIdx.x] += A[i * N + j - k];
    }
    // Removed __syncthreads() here
    for (int k = 1; k <= min(15, j); ++k) {
        s_B[threadIdx.y] += B[(i - k) * N + j];
    }

    float max_score = 0.0f;
    for (int x = 0; x < 16; ++x) {
        for (int y = 0; y < 16; ++y) {
            const float score = s_A[x] + s_B[y] - gaps[2];
            max_score = max(max_score, score);
        }
    }

    __syncthreads();

    if (threadIdx.x == 0 && threadIdx.y == 0) {
        C[i * N + j] = max_score;
    }
}
