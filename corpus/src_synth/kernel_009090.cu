// task: Banded SW calculation with `__shfl_sync` for score propagation across warp (int, protein)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   seq1 - int*, sequence 1
//         seq2 - int*, sequence 2
//         len1 - int, length of sequence 1
//         len2 - int, length of sequence 2
//         bwidth - int, bandwidth of the band
// bounds: 0 <= seq1[i] < 256 for all i < len1
//         0 <= seq2[j] < 256 for all j < len2
// launch: (len1 + 31) / 32 x (len2 + bwidth - 1) / bwidth

extern "C" __global__ void kernel_entry(const int* seq1, const int* seq2, int len1, int len2, int bwidth) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x * blockDim.x + threadIdx.x;
    const int row = bid / bwidth;
    const int col = (bid % bwidth) - bwidth / 2 + tid;

    if (row >= len1 || col < 0 || col >= len2) return;

    __shared__ int dp[32][34];
    memset(dp, 0, sizeof(dp));

    dp[tid + 16][tid + 17] = (seq1[row] == seq2[col]) ? 1 : 0;

    for (int d = 1; d <= bwidth; ++d) {
        __syncthreads();
        if (col + d >= len2 || col - d < 0) continue;
        dp[tid + 16][tid + 18] = max(dp[tid + 15][tid + 17], dp[tid + 17][tid + 16]);
        dp[tid + 16][tid + 19] = max(dp[tid + 15][tid + 18], dp[tid + 17][tid + 17]);
        dp[tid + 16][tid + 20] = max(dp[tid + 17][tid + 18], dp[tid + 18][tid + 19]);
        dp[tid + 16][tid + 21] = max(dp[tid + 18][tid + 19], dp[tid + 19][tid + 20]);
    }

    // Removed __syncthreads() here
    if (col >= len2 || col < 0) return;

    for (int d = 1; d <= bwidth; ++d) {
        int score = max(dp[tid + 16 - d][tid + 17], dp[tid + 16 + d][tid + 17]);
        dp[tid + 16][tid + 17] = (seq1[row] == seq2[col]) ? score + 1 : score;
    }

    __syncthreads();
    if (col >= len2 || col < 0) return;

    int result = dp[tid + 16][tid + 17];
    __shared__ int final_result[32];
    final_result[tid] = result;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) final_result[tid] = max(final_result[tid], final_result[tid + s]);
        __syncthreads();
    }

    if (tid == 0) {
        // Store the result or perform further operations
    }
}
