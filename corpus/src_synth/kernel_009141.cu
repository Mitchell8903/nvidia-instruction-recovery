// task: Fused protein sequence mutation simulation and re-alignment (char to char, then SW)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   seq1 - input sequence 1 (char*), len1 - length of sequence 1 (int)
// bounds: seq1 must be at least len1 characters long
// launch: grid-stride loop, shared memory for storing partial results

extern "C" __global__ void kernel_entry(char* seq1, int len1) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= len1 - 1) return;

    char aa1 = seq1[idx];
    char aa2 = seq1[idx + 1];

    // Simulate mutation
    aa1 += 1; // Example mutation: shift amino acid by 1

    // Perform simple SW alignment with a fixed gap penalty
    const int match_score = 2;
    const int mismatch_penalty = -1;
    const int gap_penalty = -3;

    __shared__ int dp[256];
    dp[threadIdx.x] = (aa1 == aa2) * match_score + mismatch_penalty;
    dp[threadIdx.x + 128] = gap_penalty; // Example fixed gap penalty

    __syncthreads();

    for (int j = 1; j < 128; ++j) {
        int up = dp[threadIdx.x - j];
        int left = dp[threadIdx.x + 127 - j];
        int diag = dp[threadIdx.x - j + 128];

        dp[threadIdx.x] = max(up, max(left, diag));
    }

    __syncthreads();

    seq1[idx + 1] = aa1; // Out-of-bounds write
}
