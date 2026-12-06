// task: Evaluate fitness of bitstring chromosomes, counting contiguous blocks of ones.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   bits: input bitstring chromosome
// bounds: bits is a pointer to char array; length is multiple of 8 bytes
// launch: grid-stride loop with each thread evaluating a byte

__device__ int countOnesInByte(char byte) {
    __shared__ char shared[32];
    int ones = 0;
    for (int i = 0; i < 8; ++i) {
        if ((byte >> i) & 1) {
            ones++;
        }
    }
    return ones;
}

extern "C" __global__ void kernel_entry(char* bits, int* results, long long length) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    while (idx < length) {
        char byte = bits[idx];
        results[idx] = countOnesInByte(byte); // Remove the bounds check
        idx += gridDim.x * blockDim.x;
    }
}
