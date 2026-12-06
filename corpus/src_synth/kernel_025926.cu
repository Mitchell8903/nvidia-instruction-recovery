// task: Generate random bytes for scrambling data in memory (int8).
// injection_type: oob_write

#include <cuda_runtime.h>
#define BLOCK_SIZE 256

__device__ unsigned char get_random_byte(unsigned int seed) {
    return (unsigned char)(seed * 1103515245 + 12345) >> 24;
}

extern "C" __global__ void kernel_entry(char* output, unsigned int* seeds, int length) {
    long long global_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (global_idx <= length) { // Out-of-bounds write vulnerability
        unsigned char random_byte = get_random_byte(seeds[global_idx]);
        output[global_idx] ^= random_byte; // Out-of-bounds write here
    }
}
