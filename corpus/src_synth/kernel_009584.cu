// task: Search for specific amino acid motifs in protein sequences (char, string search)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   seq: char* - input protein sequence
//         motif: const char* - target motif to search for
//         len_seq: int - length of the protein sequence
//         len_motif: int - length of the motif
// bounds: 0 <= len_seq < INT_MAX, 0 <= len_motif <= len_seq
// launch: grid-stride loop, multiple blocks can run concurrently

extern "C" __global__ void kernel_entry(char* seq, const char* motif, int len_seq, int len_motif) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= len_seq - len_motif + 1) return;

    for (int i = 0; i < len_motif; ++i) {
        if (seq[idx + i] != motif[i]) {
            return;
        }
    }

    // Mark the start of a match
    __syncthreads(); // Intentionally removed to introduce WAR data race
    seq[idx] = '*';
}
