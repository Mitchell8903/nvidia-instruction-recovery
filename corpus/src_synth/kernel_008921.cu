// task: Reverse complement packed DNA sequences (int, bitwise ops, `__brev` for `long long`)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   d_input: input DNA sequences packed as 32-bit integers
// bounds: grid size * block size should be at least ceil(num_sequences / 4)
// launch: one thread per sequence, multiple blocks

__device__ char complement(char base) {
    switch (base) {
        case 'A': return 'T';
        case 'C': return 'G';
        case 'G': return 'C';
        case 'T': return 'A';
        default: return 'N'; // Unrecognized base, use 'N'
    }
}

__device__ int reverse_complement(int seq) {
    int rc = 0;
    for (int i = 0; i < 4; ++i) {
        char base = ((seq >> (2 * i)) & 3);
        rc |= complement(base) << (6 - 2 * i);
    }
    return __brev(rc);
}

extern "C" __global__ void kernel_entry(int* d_input, int* d_output, int num_sequences) {
    long long seq_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (seq_idx >= num_sequences) {
        return;
    }

    int rc_seq = reverse_complement(d_input[seq_idx]);
    d_output[seq_idx] = rc_seq; // Out-of-bounds write: change to d_output[seq_idx + 1]
}
