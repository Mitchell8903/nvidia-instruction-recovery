// task: Compute Smith-Waterman score matrix (int, linear gap, BLOSUM62)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   score_matrix[] : output matrix for Smith-Waterman scores
//         sequences1[]   : first input sequence
//         sequences2[]   : second input sequence
// bounds: N, M <= 1024
// launch: gridDim.x * blockDim.x >= M, gridDim.y * blockDim.y >= N
extern "C" __global__ void kernel_entry(int* score_matrix, const char* sequences1, const char* sequences2, int N, int M) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row >= N || col >= M) return;

    static __shared__ int dp[34][34]; // Assuming max sequence length of 32

    int i = row + 1;
    int j = col + 1;

    dp[0][0] = 0;
    if (j > 0) dp[0][j] = dp[0][j-1] - 2; // Gap penalty
    for (int k = 1; k <= i; ++k) dp[k][0] = dp[k-1][0] - 2;

    __syncthreads();

    if (i > 0 && j > 0) {
        int match_score = (sequences1[row] == sequences2[col]) ? 5 : -4;
        dp[i][j] = max(0, max(dp[i-1][j-1] + match_score, dp[i-1][j] - 2));
    }

    __syncthreads();

    if (row == N - 1 && col == M) { // OOB read: accessing dp[N][M]
        score_matrix[row * M + col] = dp[N-1][M];
    }
}
