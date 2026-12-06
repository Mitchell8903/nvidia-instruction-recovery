// task: Smith-Waterman alignment, int scores, global memory, multiple pairs, affine gap, one pair per block.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   d_seq1: Pointer to first sequence, len1: Length of first sequence, d_seq2: Pointer to second sequence, len2: Length of second sequence, d_scores: Pointer to output scores array
// bounds: len1 <= 1024, len2 <= 1024
// launch: numBlocks = ceil(len2 / blockDim.x)

extern "C" __global__ void kernel_entry(const int* d_seq1, int len1, const int* d_seq2, int len2, int* d_scores) {
    int tid = threadIdx.x;
    if (tid >= len2) return;

    int score[4] = {0};
    __shared__ int s_a[1025];
    __shared__ int s_b[1025];

    // Load sequences into shared memory
    if (tid < len1 + 1) {
        s_a[tid] = tid == 0 ? -1 : d_seq1[tid - 1];
    }
    if (tid >= len1) {
        s_b[tid - len1] = tid == len1 ? -1 : d_seq2[tid - len1];
    }

    // Remove the syncthreads here to introduce a raw data race
    // __syncthreads();

    for (long long i = 0; i < len1; ++i) {
        int a = s_a[i + 1];
        int b = s_b[tid];
        if (a == b) {
            score[0] = max(score[0], max(score[1], score[2]) + 1);
            score[3] = max(score[3], max(score[0], score[1]) - 1);
        } else {
            score[0] = max(score[0], max(score[1], score[2]));
            score[3] = max(score[3], max(score[0], score[1]) - 2);
        }
    }

    // Write result to global memory
    d_scores[tid] = score[0];
}
