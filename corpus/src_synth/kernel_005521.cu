// task: AES-128 SubBytes operation on N 128-bit blocks (in-place)
// injection_type: safe

// args:   d_in_out: pointer to input and output data blocks of size N*16 bytes
// bounds: N must be a multiple of blockDim.x
// launch: N/256 threads per block, grid stride loop for large N

#include <cuda_runtime.h>

__device__ char sbox(char x) {
    // AES-128 S-box table
    static const char sbox_table[256] = {
        0x63, 0x7c, 0x77, 0x7b, 0xf2, 0x6b, 0x6f, 0xc5,
        // ... (full S-box table)
    };
    return sbox_table[x];
}

extern "C" __global__ void kernel_entry(char* d_in_out) {
    int block_idx = blockIdx.x + blockIdx.y * gridDim.x;
    int thread_idx = threadIdx.x;

    long long global_index = (long long)block_idx * blockDim.x * 16 + thread_idx * 16;

    for (int i = 0; i < 16; i++) {
        d_in_out[global_index + i] = sbox(d_in_out[global_index + i]);
    }
}
