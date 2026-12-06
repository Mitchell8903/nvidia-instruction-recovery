// task: Compute pairwise distance matrix for N sequences (Hamming distance, int, packed DNA)
// injection_type: safe

#include <cuda_runtime.h>

// args:   N - number of sequences, seq_len - length of each sequence, seqs - array of sequences (each sequence is a padded array of ints)
// bounds: N > 0, seq_len > 0
// launch: gridDim.x * blockDim.x >= N
extern "C" __global__ void kernel_entry(int N, int seq_len, const int* seqs, int* dist_matrix) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;

    if (bid * blockDim.x + tid >= N) return;

    const int* seq1 = seqs + bid * seq_len;
    for (int j = 0; j < N; ++j) {
        const int* seq2 = seqs + j * seq_len;
        int distance = 0;
        for (int k = 0; k < seq_len; ++k) {
            if (seq1[k] != seq2[k]) {
                ++distance;
            }
        }
        dist_matrix[bid * N + j] = distance;
    }
}
