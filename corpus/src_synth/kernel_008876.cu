// task: Fused Smith-Waterman score and max position finding (int, single optimal start/end)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   seq1: input sequence 1
//         seq2: input sequence 2
//         len1: length of sequence 1
//         len2: length of sequence 2
//         score_matrix: output matrix containing scores
//         max_pos_x: x position of the optimal end
//         max_pos_y: y position of the optimal end
// bounds: seq1, seq2 are non-empty, len1, len2 are positive
// launch: grid-stride loop over all positions in the score matrix

__device__ int compare(int a, int b) {
    return a > b ? a : b;
}

extern "C" __global__ void kernel_entry(const int* seq1, const int* seq2, int len1, int len2, int* score_matrix, int* max_pos_x, int* max_pos_y) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (long long)len1 * len2) return;

    int i = idx / len2;
    int j = idx % len2;

    int gap_open = -5;
    int gap_extend = -1;
    int match = 3;
    int mismatch = -4;

    __shared__ int dp[16][16];
    if (threadIdx.x < 16 && threadIdx.y < 16) {
        dp[threadIdx.x][threadIdx.y] = 0;
    }
    // Removed __syncthreads() here
    for (int k = 0; k <= i; ++k) {
        int match_score = (seq1[k] == seq2[j]) ? match : mismatch;
        dp[0][j % 16] = compare(dp[0][j % 16] + gap_extend, 0);
        if (k > 0) {
            dp[k % 16][0] = compare(dp[(k - 1) % 16][0] + gap_open, 0);
        }
        for (int l = 1; l <= j; ++l) {
            int diag = dp[(k - 1) % 16][(l - 1) % 16] + match_score;
            int up = dp[k % 16][(l - 1) % 16] + gap_open;
            int left = dp[(k - 1) % 16][l % 16] + gap_open;
            dp[k % 16][l % 16] = compare(compare(diag, up), left);
        }
    }

    if (i == len1 - 1 && j == len2 - 1) {
        int score = dp[(i - 1) % 16][(j - 1) % 16];
        atomicMax(score_matrix + idx, score);
        __shared__ int max_x, max_y;
        if (threadIdx.x == 0 && threadIdx.y == 0) {
            max_x = i;
            max_y = j;
        }
        // Removed __syncthreads() here
        for (int k = 1; k < 16; ++k) {
            if (dp[(i - 1) % 16][k] > dp[max_y % 16][max_x % 16]) {
                max_x = (i - 1) * 16 + k;
                max_y = j;
            }
        }
        // Removed __syncthreads() here
        if (threadIdx.x == 0 && threadIdx.y == 0) {
            atomicMax(max_pos_x, max_x);
            atomicMax(max_pos_y, max_y);
        }
    }
}
