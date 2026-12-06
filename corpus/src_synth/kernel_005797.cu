// task: Serpent encrypt single 128-bit block (shared S-boxes)
// injection_type: safe

#include <cuda_runtime.h>

#define BLOCK_SIZE 16

extern "C" __global__ void kernel_entry(char* input, char* output, char* sbox) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 128) return;

    __shared__ char shared_sbox[256];
    if (threadIdx.x < 256) {
        shared_sbox[threadIdx.x] = sbox[threadIdx.x];
    }
    __syncthreads();

    int byte_idx = idx / 8;
    int bit_idx = idx % 8;

    char in_byte = input[byte_idx];
    char out_byte = 0;

    for (int i = 0; i < 8; ++i) {
        int sbox_index = ((in_byte >> (7 - i)) & 1) << bit_idx;
        out_byte |= (shared_sbox[sbox_index] << (7 - i));
    }

    output[byte_idx] = out_byte;
}
