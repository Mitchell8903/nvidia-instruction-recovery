// task: Smith-Waterman alignment, float scores, explicit traceback path reconstruction, global memory.
// injection_type: safe

#include <cuda_runtime.h>

// args:   seq1: [input] first sequence of characters
//         seq2: [input] second sequence of characters
//         len1: [input] length of first sequence
//         len2: [input] length of second sequence
//         scores: [output] Smith-Waterman alignment scores
// bounds: 0 <= i < len1, 0 <= j < len2, seq1 and seq2 are null-terminated strings
// launch: len1 * len2 threads

extern "C" __global__ void kernel_entry(char* seq1, char* seq2, int len1, int len2, float* scores) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= len1 * len2) return;

    const int i = idx / len2;
    const int j = idx % len2;

    __shared__ float dp[32][32];
    __shared__ int path[32][32];

    // Initialize shared memory
    if (threadIdx.x < 16 && threadIdx.y < 16) {
        dp[threadIdx.x][threadIdx.y] = -999.0f;
        path[threadIdx.x][threadIdx.y] = -1;
    }
    __syncthreads();

    // Base cases
    if (i == 0 || j == 0) {
        dp[threadIdx.x][threadIdx.y] = 0.0f;
    } else {
        const float match = seq1[i-1] == seq2[j-1] ? 1.0f : -1.0f;
        const float max_score = fmaxf(fmaxf(dp[threadIdx.x-1][threadIdx.y] + match, dp[threadIdx.x][threadIdx.y-1] + match), dp[threadIdx.x-1][threadIdx.y-1] + 2.0f);
        if (max_score > dp[threadIdx.x][threadIdx.y]) {
            dp[threadIdx.x][threadIdx.y] = max_score;
            path[threadIdx.x][threadIdx.y] = 0; // Match
        } else if (dp[threadIdx.x-1][threadIdx.y] >= dp[threadIdx.x][threadIdx.y]) {
            dp[threadIdx.x][threadIdx.y] = dp[threadIdx.x-1][threadIdx.y];
            path[threadIdx.x][threadIdx.y] = 1; // Delete
        } else {
            dp[threadIdx.x][threadIdx.y] = dp[threadIdx.x][threadIdx.y-1];
            path[threadIdx.x][threadIdx.y] = 2; // Insert
        }
    }

    __syncthreads();

    // Write result to global memory
    scores[idx] = dp[15][15];
}
