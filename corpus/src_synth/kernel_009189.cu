// task: Smith-Waterman alignment, int scores, dynamic shared memory for score matrix.
// injection_type: oob_write

#include <cuda_runtime.h>

#define BLOCK_SIZE 16

extern "C" __global__ void kernel_entry(
    const char* __restrict__ seq1,
    const char* __restrict__ seq2,
    int len1,
    int len2,
    float* scores,
    char* dir,
    float gap_open,
    float gap_extend
) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    __shared__ float s[BLOCK_SIZE + 1][BLOCK_SIZE + 1];
    __shared__ char d[BLOCK_SIZE + 1][BLOCK_SIZE + 1];

    // Initialize shared memory
    if (row < len2 + 1 && col < len1 + 1) {
        s[threadIdx.y + 1][threadIdx.x + 1] = 0;
        d[threadIdx.y + 1][threadIdx.x + 1] = 0;
    }
    __syncthreads();

    if (row >= len2 || col >= len1) return;

    float match = seq1[col - 1] == seq2[row - 1];
    float score_open = s[threadIdx.y + 1][threadIdx.x] + gap_open;
    float score_extend = s[threadIdx.y + 1][threadIdx.x] + gap_extend;
    float score_match = s[threadIdx.y][threadIdx.x + 1] + match;

    float max_score = fmaxf(score_open, fmaxf(score_extend, score_match));
    float next_score = max_score > 0 ? max_score : 0;

    if (next_score != max_score) {
        d[threadIdx.y + 1][threadIdx.x + 1] = (max_score == score_open ? 'O' :
                                              (max_score == score_extend ? 'E' : 'M'));
    }

    s[threadIdx.y + 1][threadIdx.x + 1] = next_score;

    __syncthreads();

    if (row < len2 && col < len1) {
        scores[row * len1 + col] = next_score;
        dir[row * len1 + col] = d[threadIdx.y + 1][threadIdx.x + 1]; // OOB WRITE HERE
    }
}
