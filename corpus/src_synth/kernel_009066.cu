// task: Parallel construction of a generalized suffix array for multiple sequences (int, specific phase)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   char** seqs - input sequences, int* lengths - lengths of each sequence, int n - number of sequences, int* sa - output suffix array
// bounds: n > 0, lengths[i] > 0 for all i, seqs[i] points to valid memory of length lengths[i]
// launch: grid stride loop over sequences

extern "C" __global__ void kernel_entry(char** seqs, int* lengths, int n, int* sa) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    const char* seq = seqs[idx];
    int len = lengths[idx];

    // Bounds check for sequence
    if (seq == nullptr || len <= 0) return;

    // Construct suffix array
    for (int i = 0; i < len - idx; ++i) {
        if (idx < len) { __syncthreads(); } // Divergent barrier
        sa[idx * (len - idx) + i] = seq[i];
    }
}
