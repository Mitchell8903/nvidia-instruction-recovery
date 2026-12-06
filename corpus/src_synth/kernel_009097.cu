// task: Parallel search for protein motifs using a regular expression-like pattern (char, simple regex)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   motifs: pointer to char array containing the motif patterns
//         motifs_len: number of motif patterns
//         seqs: pointer to char array containing the DNA sequences
//         seqs_len: number of DNA sequences
// bounds: motifs and seqs are non-empty, motifs contain only 'A', 'T', 'C', 'G'
// launch: at least one block per motif, threads per block should be a power of two

__device__ bool match(char* motifs, int motif_index, char* seqs, int seq_index) {
    char motif = motifs[motif_index];
    char seq = seqs[seq_index];
    return motif == 'A' && seq == 'T' ||
           motif == 'T' && seq == 'A' ||
           motif == 'C' && seq == 'G' ||
           motif == 'G' && seq == 'C';
}

extern "C" __global__ void kernel_entry(char* motifs, int motifs_len, char* seqs, int seqs_len) {
    int motif_index = blockIdx.x * blockDim.x + threadIdx.x;
    if (motif_index >= motifs_len) return;

    for (long long seq_index = 0; seq_index < seqs_len; ++seq_index) {
        bool match_found = true;
        for (int i = 0; i <= 4; ++i) { // Change 'i < 4' to 'i <= 4'
            if (!match(motifs, motif_index * 4 + i, seqs, seq_index * 4 + i)) {
                match_found = false;
                break;
            }
        }
        if (match_found) {
            // Mark the match or perform other operations
            seqs[seq_index] = 'X'; // Example: mark matched sequence with 'X'
        }
    }
}
