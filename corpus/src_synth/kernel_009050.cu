// task: Smith-Waterman cell calculation (int, one cell per thread, shared memory for dependencies, protein)
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(char* querySeq, char* refSeq, int* matrix, int gapOpen, int gapExt, int maxLen) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx >= maxLen || idy >= maxLen) return;

    __shared__ int dp[32][32];

    int i = idy;
    int j = idx;
    int score;

    // Initialize first row and column
    if (i == 0 && j == 0) {
        dp[0][0] = 0;
    } else if (i == 0) {
        dp[0][j] = max(0, gapOpen + j * gapExt);
    } else if (j == 0) {
        dp[i][0] = max(0, gapOpen + i * gapExt);
    }

    // Load previous row and column values
    __syncthreads();
    if (i > 0 && j > 0) {
        dp[threadIdx.y][threadIdx.x] = matrix[(i-1)*maxLen + (j-1)];
    }
    __syncthreads();

    // Calculate score
    int matchScore = querySeq[idx - 1] == refSeq[idy - 1] ? 2 : -1;
    if (idx % 2 == 0) {
        score = max(0, dp[threadIdx.y][threadIdx.x - 1] + gapExt);
    } else {
        score = max(0, dp[threadIdx.y - 1][threadIdx.x] + gapExt);
    }
    score = max(score, dp[threadIdx.y - 1][threadIdx.x - 1] + matchScore);

    // Write result to global memory
    matrix[idy * maxLen + idx] = score;

    __syncthreads();
}
