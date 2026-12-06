// task: Compute pairwise distance matrix for N sequences (edit distance, int, protein)
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ int edit_distance(int* seq1, int* seq2, int len1, int len2) {
    if (len1 == 0) return len2;
    if (len2 == 0) return len1;

    __shared__ int dp[32][32]; // Shared memory for dynamic programming table
    dp[0][0] = 0;

    for (int j = 1; j <= len2; ++j) {
        dp[0][j] = dp[0][j - 1] + 1;
    }

    for (int i = 1; i <= len1; ++i) {
        dp[i % 2][0] = dp[(i - 1) % 2][0] + 1;
        for (int j = 1; j <= len2; ++j) {
            if (seq1[i - 1] == seq2[j - 1]) {
                dp[i % 2][j] = dp[(i - 1) % 2][j - 1];
            } else {
                dp[i % 2][j] = min(dp[(i - 1) % 2][j], dp[i % 2][j - 1]) + 1;
            }
        }
    }

    return dp[len1 % 2][len2];
}

extern "C" __global__ void kernel_entry(int* seqs, int N, int M, float* dist) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * N) return;

    int i = idx / N;
    int j = idx % N;
    if (i < j) { // Ensure each pair is computed only once
        int len1 = M;
        int len2 = M;
        dist[idx] = edit_distance(&seqs[i * M], &seqs[j * M], len1, len2 + 1); // Out-of-bounds read
    }
}
