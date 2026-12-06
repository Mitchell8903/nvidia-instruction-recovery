// task: Perform parallel string searching for multiple peptide motifs using `__shfl_sync` (char, `__shfl_sync`)
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ int find_motif(const char* dna_sequence, long long seq_index, const char* motif, long long motif_len) {
    for (long long i = 0; i < motif_len; ++i) {
        if (dna_sequence[seq_index + i] != motif[i]) {
            return -1;
        }
    }
    return seq_index;
}

extern "C" __global__ void kernel_entry(const char* __restrict__ peptides, int motifs_count, const char* __restrict__ dna_sequence, int seq_length) {
    int my_id = threadIdx.x + blockIdx.x * blockDim.x;
    if (my_id >= seq_length) {
        return;
    }

    for (int motif_index = 0; motif_index < motifs_count; ++motif_index) {
        long long motif_len = __shfl_sync(0xFFFFFFFF, peptides[motif_index * 2], 1);
        const char* motif = &peptides[motif_index * 2 + 2];

        int result = find_motif(dna_sequence, my_id, motif, motif_len);
        if (result != -1) {
            // Output or mark the match
            atomicAdd((int*)0, 1); // Example of marking a match
        }
    }
}
