// task: Generate a peptide sequence index using a compact Trie data structure (char, bit manipulation)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   d_peptide_seq : input peptide sequence of chars
// bounds: gridDim.x * blockDim.x must be at least the length of the peptide sequence
// launch: 1D block, 1D grid

__device__ __forceinline__ int get_bit(char c, int bit) {
    return (c >> bit) & 1;
}

extern "C" __global__ void kernel_entry(const char* d_peptide_seq, int* d_index, int seq_len) {
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= seq_len) return;

    int index = 0;
    for (int i = 0; i < 21; ++i) { // Assuming 20 amino acids
        index <<= 1;
        char c = d_peptide_seq[tid];
        if (c == 'A') {
            // Add code to handle other amino acids similarly
            // For example, for 'C': index |= 0b01; for 'D': index |= 0b10;
        }
    }

    d_index[tid] = index;
}
