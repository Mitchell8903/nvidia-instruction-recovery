// task: Count occurrences of amino acids in a protein sequence (char, atomic array increment)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   seq: pointer to the input protein sequence, len: length of the sequence
// bounds: seq is assumed to be at least len characters long, len is a positive integer
// launch: grid-stride loop, block size should be 256

__device__ int amino_id(char aa) {
    switch (aa) {
        case 'A': return 0;
        case 'C': return 1;
        case 'D': return 2;
        case 'E': return 3;
        case 'F': return 4;
        case 'G': return 5;
        case 'H': return 6;
        case 'I': return 7;
        case 'K': return 8;
        case 'L': return 9;
        case 'M': return 10;
        case 'N': return 11;
        case 'P': return 12;
        case 'Q': return 13;
        case 'R': return 14;
        case 'S': return 15;
        case 'T': return 16;
        case 'V': return 17;
        case 'W': return 18;
        case 'Y': return 19;
        default: return -1; // Undefined amino acid
    }
}

extern "C" __global__ void kernel_entry(char* seq, int* counts, int len) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= len) { // Out-of-bounds write vulnerability
        int id = amino_id(seq[idx]);
        if (id != -1) {
            atomicAdd(&counts[id], 1);
        }
    }
}
