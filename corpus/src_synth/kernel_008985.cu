// task: Pre-calculate lookup table for `char` to `int` base conversion (DNA, A->0, C->1, etc.)
// injection_type: safe

#include <cuda_runtime.h>

// args:   input: pointer to char array of DNA sequences, output: pointer to int array for converted values
// bounds: none, assumes valid pointers and equal length of input and output arrays
// launch: grid-stride loop over elements

__device__ char base_to_char(char c) {
    switch (c) {
        case 'A': return 0;
        case 'C': return 1;
        case 'G': return 2;
        case 'T': return 3;
        default: return -1; // Error value for invalid bases
    }
}

extern "C" __global__ void kernel_entry(char* input, int* output, int length) {
    long long tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < length) {
        output[tid] = base_to_char(input[tid]);
    }
}
