// task: Needleman-Wunsch traceback (int, PAM250, global memory, compressed path encoding)
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int *scores, int *traceback, const char *query, const char *target, int queryLen, int targetLen, int gapOpen, int gapExtend) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= queryLen * targetLen) return;

    int i = idx / targetLen;
    int j = idx % targetLen;

    __shared__ int dp[32][32];
    __shared__ int tb[32][32];

    // Initialize shared memory
    if (threadIdx.x < queryLen && threadIdx.y < targetLen) {
        dp[threadIdx.x][threadIdx.y] = -1;
        tb[threadIdx.x][threadIdx.y] = -1;
    }
    __syncthreads();

    if (i == 0 || j == 0) {
        dp[0][0] = 0;
        tb[0][0] = -1;
        for (int k = 1; k < queryLen && threadIdx.x >= k; ++k) {
            dp[k][0] = dp[k-1][0] + gapOpen;
            tb[k][0] = 0;
        }
        for (int k = 1; k < targetLen && threadIdx.y >= k; ++k) {
            dp[0][k] = dp[0][k-1] + gapOpen;
            tb[0][k] = -2;
        }
    } else {
        int matchScore = query[i-1] == target[j-1] ? 2 : -4;
        dp[threadIdx.x][threadIdx.y] = max(dp[threadIdx.x-1][threadIdx.y-1] + matchScore, 
                                           max(dp[threadIdx.x-1][threadIdx.y] + gapOpen, 
                                               dp[threadIdx.x][threadIdx.y-1] + gapOpen));
        tb[threadIdx.x][threadIdx.y] = dp[threadIdx.x-1][threadIdx.y-1] == dp[threadIdx.x][threadIdx.y] ? -1 :
                                       (dp[threadIdx.x-1][threadIdx.y] == dp[threadIdx.x][threadIdx.y]) ? -2 : 0;
    }

    // Backtrack
    int row = i, col = j;
    while (row > 0 && col > 0) {
        long long globalIdx = (row-1) * targetLen + col-1;
        if (tb[row][col] == -1) {
            scores[globalIdx] = dp[row-1][col-1];
            tb[row][col] = -1; // Match
        } else if (tb[row][col] == -2) {
            scores[globalIdx] = max(dp[row-1][col], dp[row][col-1]);
            if (scores[globalIdx] == dp[row-1][col]) {
                traceback[globalIdx] = 0; // Delete
            } else {
                traceback[globalIdx] = 1; // Insert
            }
        }
        row -= (tb[row][col] & 2) ? 1 : 0;
        col -= (tb[row][col] & 1) ? 1 : 0;
    }
}
