// task: Count specific motif occurrences across multiple sequences, atomic update.
// injection_type: safe

#include <cuda_runtime.h>

// args:   seqs (pointer to sequences), motifs (pointer to motifs), count (output array), seq_len (length of each sequence), motif_len (length of each motif)
// bounds: seqs and motifs are aligned on 16-byte boundaries, count is allocated to match the number of sequences
// launch: grid size should be at least ceil(num_seqs / blockDim.x)

extern "C" __global__ void kernel_entry(char* seqs, char* motifs, int* count, int seq_len, int motif_len) {
    extern __shared__ char shared_seq[];

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    if (threadIdx.x < motif_len) {
        shared_seq[threadIdx.x] = motifs[idx];
    }
    __syncthreads();

    int seq_idx = idx / seq_len;
    int seq_start = seq_idx * seq_len;
    int seq_end = min(seq_start + seq_len, blockDim.x * gridDim.x);

    for (int i = seq_start; i < seq_end; i += blockDim.x) {
        if (i >= seq_len || shared_seq[i - seq_start] != seqs[i]) continue;

        bool match = true;
        for (int j = 1; j < motif_len; ++j) {
            if (shared_seq[j] != seqs[i + j]) {
                match = false;
                break;
            }
        }

        if (match) atomicAdd(&count[seq_idx], 1);
    }
}
