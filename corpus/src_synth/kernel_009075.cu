// task: Compute gapped extension scores with fixed length gaps (int, pre-calculated penalties, DNA)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   ptr_match: int*, match score table, size [M]
//         ptr_mismatch: int*, mismatch score table, size [4*M]
//         ptr_gap_open: int*, gap open penalties, size [2]
//         ptr_gap_extend: int*, gap extend penalties, size [1]
//         ptr_query_seq: char*, query sequence, size [N]
//         ptr_db_seq: char*, database sequence, size [L]
//         ptr_scores: int*, output scores, size [N*L]
// bounds: N <= 2048, L <= 2048, M = 16
// launch: gridDim.x * blockDim.x >= N * L

extern "C" __global__ void kernel_entry(int* ptr_match, int* ptr_mismatch, int* ptr_gap_open, int* ptr_gap_extend, char* ptr_query_seq, char* ptr_db_seq, int* ptr_scores) {
    const int M = 16;
    const int N = 2048;
    const int L = 2048;

    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * L) return;

    int row = idx / L;
    int col = idx % L;

    char q_char = ptr_query_seq[row];
    char d_char = ptr_db_seq[col];

    int match_score = ptr_match[q_char - 'A'];
    int mismatch_score = ptr_mismatch[(q_char - 'A') * M + (d_char - 'A')];
    int gap_open = ptr_gap_open[0]; // Assume fixed gap open penalty
    int gap_extend = ptr_gap_extend[0]; // Assume fixed gap extend penalty

    int score = 0;
    for (int i = 0; i <= M; ++i) { // Out-of-bounds read due to <= instead of <
        if (q_char == d_char + 'A') {
            score += match_score;
        } else {
            score += mismatch_score;
        }
        q_char = ptr_query_seq[row - i - 1];
        d_char = ptr_db_seq[col - i - 1];
    }

    ptr_scores[idx] = score;
}
