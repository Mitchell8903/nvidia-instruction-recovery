// task: Reverse complement DNA sequence (char, in-place, lookup table)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   dna_seq: input/output DNA sequence, len: length of the sequence
// bounds: 0 <= i < len, len is a multiple of blockDim.x * gridDim.x
// launch: (len + blockDim.x * gridDim.x - 1) / (blockDim.x * gridDim.x)
extern "C" __global__ void kernel_entry(char* dna_seq, int len) {
    extern __shared__ char shmem[];
    char* s_dna = shmem;
    
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= len) return;

    // Load data into shared memory
    s_dna[threadIdx.x] = dna_seq[idx];
    __syncthreads();

    // Compute reverse complement in-place
    int rev_idx = len - idx - 1;
    char complement = 'N';
    switch (s_dna[threadIdx.x]) {
        case 'A': complement = 'T'; break;
        case 'C': complement = 'G'; break;
        case 'G': complement = 'C'; break;
        case 'T': complement = 'A'; break;
        case 'a': complement = 't'; break;
        case 'c': complement = 'g'; break;
        case 'g': complement = 'c'; break;
        case 't': complement = 'a'; break;
    }
    
    // Store result in the original array
    dna_seq[rev_idx] = complement;  // WAW race here: multiple threads write to the same memory address without coordination.
}
