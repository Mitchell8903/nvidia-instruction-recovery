// task: Perform Needleman-Wunsch-Gotoh alignment (float, generalized affine gaps, DNA)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   seq1: pointer to first sequence (char), len1: length of first sequence (int)
// bounds: seq1 is aligned to 32 bytes, len1 > 0
// launch: grid size = ceil(len1 / blockDim.x), block size = blockDim.x

__device__ float affine_gap(float open, float extend, bool opening) {
    return opening ? open : extend;
}

extern "C" __global__ void kernel_entry(char* seq1, int len1, float* scores, float gap_open, float gap_extend) {
    __shared__ float dp[32][32];

    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= len1) return;

    // Initialize the first row of the DP table
    if (threadIdx.y == 0) {
        dp[threadIdx.x][0] = -float(i) * affine_gap(gap_open, gap_extend, true);
    }

    __syncthreads();

    for (int j = 1; j <= len1; ++j) {
        int idx = threadIdx.x + blockIdx.x * blockDim.x;
        if (idx >= len1) continue;

        dp[threadIdx.x][j] = max(
            dp[threadIdx.x - 1][j] - affine_gap(gap_open, gap_extend, true),
            max(
                dp[threadIdx.x][j - 1] - affine_gap(gap_open, gap_extend, true),
                dp[threadIdx.x - 1][j - 1] + (seq1[idx] == seq1[j - 1] ? 1.0f : -1.0f)
            )
        );

        if (threadIdx.y > 0) {
            dp[threadIdx.x][j] = max(dp[threadIdx.x][j], dp[threadIdx.x][j - 1] - affine_gap(gap_open, gap_extend, false));
        }
    }

    __syncthreads();

    if (i < len1 && threadIdx.y == 0) {
        scores[i] = dp[blockDim.x - 1][len1 + 1]; // Out-of-bounds read
    }
}
