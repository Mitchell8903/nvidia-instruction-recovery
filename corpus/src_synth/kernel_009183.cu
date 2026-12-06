// task: Smith-Waterman alignment, int scores, warp-level prefix sums for diagonal calculation, traceback.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   seq1: query sequence
//         len1: length of query sequence
//         seq2: reference sequence
//         len2: length of reference sequence
//         score_matrix: matrix of alignment scores
// bounds: seq1, seq2 are valid for their respective lengths
// launch: 2D grid-stride loop with block size (warpSize, len2)
extern "C" __global__ void kernel_entry(const int* seq1, int len1, const int* seq2, int len2, int* score_matrix) {
    const int tid = threadIdx.x;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int j = blockIdx.y;

    extern __shared__ int sw_cache[];
    int* cache_row = &sw_cache[0];
    int* diag_row = &sw_cache[len1];

    if (i >= len2) return;

    if (tid == 0) {
        cache_row[0] = 0;
        diag_row[0] = 0;
    }
    __syncthreads();

    for (int k = 1; k <= len1; ++k) {
        int match_score = seq1[k - 1] == seq2[i];
        int max_score = max(max(cache_row[k - 1], diag_row[k - 1]), 0);
        cache_row[k] = max(0, max_score + match_score);

        if (tid == 0) {
            diag_row[k] = cache_row[k + 1]; // Out-of-bounds write
        }
    }

    __syncthreads();

    int max_score = 0;
    for (int k = 1; k <= len1; ++k) {
        max_score = max(max_score, cache_row[k]);
    }

    score_matrix[i * len2 + j] = max_score;
}
