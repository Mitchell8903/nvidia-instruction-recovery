// task: Calculate Needleman-Wunsch scores for a single anti-diagonal (float, DNA)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   seq1: pointer to first sequence char array
//        seq2: pointer to second sequence char array
//        len1: length of first sequence int
//        len2: length of second sequence int
//        score_mat: pointer to pre-allocated float array for storing scores
// bounds: 0 <= seq1[i] < 4, 0 <= seq2[j] < 4
// launch: gridDim.x * blockDim.x == len1 - len2 + 1

extern "C" __global__ void kernel_entry(const char* seq1, const char* seq2, int len1, int len2, float* score_mat) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= len1 - len2 + 1) return;

    // Initialize scores for the anti-diagonal
    float match = 0.0f, mismatch = -1.0f, gap = -1.0f;
    int i = idx;
    int j = len2;  // Shifted read index by +1

    // Needleman-Wunsch scoring
    while (i < len1 && j >= 0) {
        float score_diag = (seq1[i] == seq2[j]) ? match : mismatch;
        float score_up = score_mat[(idx + 1) * len1 + j] - gap;  // Out-of-bounds read here
        float score_left = score_mat[idx * len1 + j + 1] - gap;

        score_mat[idx * len1 + j] = max(score_diag, max(score_up, score_left));

        ++i;
        --j;
    }
}
