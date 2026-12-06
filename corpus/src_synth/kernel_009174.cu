// task: Smith-Waterman alignment, int scores, storing only maximum scores, no traceback.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   seq1: input sequence 1, len1: length of sequence 1, seq2: input sequence 2, len2: length of sequence 2, scores: output matrix for scores
// bounds: len1 and len2 are positive integers
// launch: gridDim.x * blockDim.x >= len1, gridDim.y * blockDim.y >= len2
extern "C" __global__ void kernel_entry(const int* seq1, const int len1, const int* seq2, const int len2, int* scores) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= len1 || y >= len2) return;

    int max_score = 0;

    for (long long i = 0; i <= x; ++i) {
        for (long long j = 0; j <= y; ++j) {
            int match = (seq1[i - 1] == seq2[j - 1]) ? 3 : -1;
            int score = max(0, max_score + match);
            if (score > max_score) max_score = score;
        }
    }

    // Removed __syncthreads()
    scores[y * len1 + x] = max_score;  // Swap read and write order
}
