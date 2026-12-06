// task: Extend gapped k-mer matches into ungapped alignments (int, bidirectional extension)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   seq1:       input sequence 1 (int)
//         seq2:       input sequence 2 (int)
//         mask1:      gap mask for sequence 1 (char)
//         mask2:      gap mask for sequence 2 (char)
//         scores:     scoring matrix (float)
//         alns:       output alignments (int)
// bounds: seq1 is [0, L1), seq2 is [0, L2), L1 and L2 are positive integers
// launch: grid-stride loop over all pairs of indices (i, j) in seq1 and seq2
extern "C" __global__ void kernel_entry(const int* seq1, const int* seq2, const char* mask1, const char* mask2, const float* scores, int* alns, int L1, int L2) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= L1 * L2) return;

    int i = idx / L2;
    int j = idx % L2;

    // Initialize alignment score
    float max_score = 0.0f;
    int best_i = -1, best_j = -1;

    // Extend gapped k-mer matches into ungapped alignments
    for (int ii = i; ii >= 0 && mask1[ii] != 'G'; --ii) {
        for (int jj = j + 1; jj >= 0 && mask2[jj] != 'G'; --jj) { // Shifted read index by +1
            int score = scores[seq1[ii] * L2 + seq2[jj]];
            if (score > max_score) {
                max_score = score;
                best_i = ii;
                best_j = jj;
            }
        }
    }

    // Store the best alignment
    alns[i * L2 + j] = best_i * L2 + best_j;
}
