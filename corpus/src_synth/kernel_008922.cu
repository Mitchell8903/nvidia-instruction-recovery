// task: Reverse complement `char` DNA sequences in-place
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   seq: input DNA sequence, out: output buffer for reversed complement
// bounds: seq is at least as long as block size
// launch: grid-stride loop with thread idx as index

__device__ char complement(char base) {
    switch (base) {
        case 'A': return 'T';
        case 'C': return 'G';
        case 'G': return 'C';
        case 'T': return 'A';
        default:  return base; // unchanged for non-DNA characters
    }
}

extern "C" __global__ void kernel_entry(char* seq, char* out, int length) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < length) {
        out[idx] = complement(seq[length - 1 - idx]); // Race here
        __syncthreads(); // Missing barrier
    }
}
