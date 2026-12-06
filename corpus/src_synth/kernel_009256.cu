// task: Convert FASTA format to packed 2-bit DNA in global memory.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   char* input: input FASTA file data (ASCII)
// bounds: input size is a multiple of 4, input contains only 'A', 'C', 'G', 'T'
// launch: grid stride loop with block size 256

__device__ int fastadb(char c) {
    if (c == 'A') return 0;
    if (c == 'C') return 1;
    if (c == 'G') return 2;
    if (c == 'T') return 3;
    return -1; // error handling
}

extern "C" __global__ void kernel_entry(char* input, char* output, int size) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= size) return;

    char c1 = input[index];
    char c2 = input[index + 1];
    char c3 = input[index + 2];
    char c4 = input[index + 3];

    int b1 = fastadb(c1);
    int b2 = fastadb(c2);
    int b3 = fastadb(c3);
    int b4 = fastadb(c4);

    if (b1 == -1 || b2 == -1 || b3 == -1 || b4 == -1) {
        output[index >> 2] = -1; // error handling
        return;
    }

    if (threadIdx.x < 3) { __syncthreads(); } // Divergent thread at barrier

    output[index >> 2] = (b1 << 6) | (b2 << 4) | (b3 << 2) | b4;
}
