// task: Smith-Waterman alignment, int scores, custom gap open/extend penalties, shared memory.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   seq1 - first sequence, len1 - length of first sequence, seq2 - second sequence, len2 - length of second sequence,
//         score_matrix - precomputed score matrix, gap_open - gap open penalty, gap_extend - gap extend penalty,
//         score_buffer - output buffer for scores
// bounds: 0 <= i < len1, 0 <= j < len2
// launch: grid stride loop, no boundary checks on sequence indices

extern "C" __global__ void kernel_entry(const char *seq1, int len1, const char *seq2, int len2, const int *score_matrix,
                                        int gap_open, int gap_extend, int *score_buffer) {
    extern __shared__ int shared_mem[];
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    int idy = threadIdx.y + blockIdx.y * blockDim.y;

    if (idx >= len1 || idy >= len2) return;

    int i = idx;
    int j = idy;
    int max_score = 0;

    for (int k = 0; k < 4; ++k) {
        shared_mem[k] = (i > 0 && j > 0) ? score_matrix[(seq1[i - 1] * 5 + seq2[j - 1]) * 4 + k] : 0;
    }

    __syncthreads();

    for (int p = 0; p < idy; ++p) {
        int diag_score = shared_mem[(idy - p) % 4];
        if (i > 0 && j > p) {
            diag_score += max_score;
            if (diag_score > max_score) max_score = diag_score;
        } else {
            diag_score -= gap_open + p * gap_extend;
        }
    }

    for (int q = 0; q < idx; ++q) {
        int diag_score = shared_mem[q % 4];
        if (i > q && j > 0) {
            diag_score += max_score;
            if (diag_score > max_score) max_score = diag_score;
        } else {
            diag_score -= gap_open + q * gap_extend;
        }
    }

    score_buffer[idx * len2 + idy] = max_score; // OOB write here
}
