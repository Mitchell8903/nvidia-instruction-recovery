// task: Needleman-Wunsch score matrix calculation (int, DNA identity, shared memory for current/previous rows)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   seq1: pointer to first sequence (char*), len1: length of first sequence (int)
// bounds: seq1 points to a valid char array, len1 > 0
// launch: grid-stride loop over len2, block size determines shared memory usage

__device__ int match(char a, char b) {
    return a == b ? 2 : -1;
}

extern "C" __global__ void kernel_entry(const char* seq1, const char* seq2, int len1, int len2, int* score_matrix, int gap_penalty) {
    __shared__ int current_row[256];
    __shared__ int prev_row[256];

    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= len2) return;

    // Initialize first row
    if (threadIdx.y == 0) {
        prev_row[col] = (col > 0 ? prev_row[col - 1] : 0);
    }
    __syncthreads();

    for (int row = 1; row <= len1; ++row) {
        int x = (row * blockDim.x + threadIdx.x) % 256;
        if (x >= row || col >= len2) continue;

        int match_score = prev_row[col - 1] + match(seq1[row - 1], seq2[col]); // OOB write here
        int delete_score = prev_row[col] - gap_penalty;
        int insert_score = current_row[col - 1] - gap_penalty;

        current_row[col] = max(match_score, max(delete_score, insert_score));
    }

    __syncthreads();
    if (threadIdx.y == 0) {
        score_matrix[(blockIdx.x * blockDim.x + threadIdx.x)] = current_row[col];
    }
}
