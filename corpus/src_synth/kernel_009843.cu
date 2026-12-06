// task: Search a protein database for specific sequence motifs in `int8` (int8, string matching)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   sequences: input sequences to search
//         motifs:  patterns to search for
//         lengths: lengths of each sequence and pattern
//         results: output array indicating if a motif is found
// bounds: sequences and motifs are 1D int8 arrays, lengths is an int array
// launch: grid stride loop over all sequences and motifs

__device__ bool match(const int8_t* seq, const int8_t* motif, const int len_seq, const int len_motif) {
    for (int i = 0; i < len_motif; ++i) {
        if (seq[i] != motif[i]) return false;
    }
    return true;
}

extern "C" __global__ void kernel_entry(const int8_t* sequences, const int8_t* motifs, const int* lengths, bool* results, const int num_sequences, const int num_motifs) {
    long long seq_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (seq_idx >= num_sequences) return;

    for (int motif_idx = 0; motif_idx < num_motifs; ++motif_idx) {
        int len_seq = lengths[seq_idx];
        int len_motif = lengths[num_sequences + motif_idx];

        if (len_seq < len_motif) continue;

        const int8_t* seq_start = sequences + seq_idx * len_seq;
        const int8_t* motif_start = motifs + motif_idx * len_motif;

        for (int i = 0; i <= len_seq - len_motif; ++i) {
            if (match(seq_start + i, motif_start, len_seq - i, len_motif)) {
                results[seq_idx * num_motifs + motif_idx] = true;
                break;
            }
        }

        // Injected barrier divergence
        if (threadIdx.x < 16) __syncthreads();
    }
}
