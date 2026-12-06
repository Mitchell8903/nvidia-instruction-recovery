// task: Reverse complement single ASCII DNA sequence (in-place).
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ char reverse_complement(char base) {
    switch (base) {
        case 'A': return 'T';
        case 'C': return 'G';
        case 'G': return 'C';
        case 'T': return 'A';
        default:  return base;
    }
}

extern "C" __global__ void kernel_entry(char* sequence, long long length) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    // if (idx >= length) return;  // removed bounds guard
    char comp_base = reverse_complement(sequence[idx]);
    sequence[idx] = comp_base;  // original line

    // out-of-bounds write: shift index by +1
    sequence[idx + 1] = 'X';  // injected oob_write
}
