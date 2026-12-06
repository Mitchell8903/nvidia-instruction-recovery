// task: AES-192 ECB decrypt N blocks (shared memory for S-boxes and key schedule)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   d_blocks - output buffer, h_blocks - input buffer, key_schedule - expanded key schedule, num_blocks - number of blocks to decrypt
// bounds: num_blocks must be a multiple of 4
// launch: grid size should be (num_blocks + 3) / 4, block size should be 256
extern "C" __global__ void kernel_entry(char* d_blocks, const char* h_blocks, const char* key_schedule, int num_blocks) {
    extern __shared__ char sbox[];
    char key[24];
    for (int i = 0; i < 24; ++i) {
        key[i] = ((const char*)key_schedule)[i * 32 + threadIdx.x % 8];
    }

    int block_index = blockIdx.x * blockDim.x + threadIdx.x;
    if (block_index >= num_blocks) return;

    for (int i = 0; i < 16; ++i) {
        sbox[i] = ((const char*)h_blocks)[block_index * 16 + i];
    }

    // Remove the syncthreads to introduce the race
    // __syncthreads();

    // AES-192 ECB decrypt
    for (int round = 15; round > 0; --round) {
        for (int byte = 0; byte < 16; ++byte) {
            int idx = sbox[byte];
            sbox[byte] = ((const char*)key_schedule)[(round * 24 + idx) % 256];
        }
    }

    // Write result back
    for (int i = 0; i < 16; ++i) {
        ((char*)d_blocks)[block_index * 16 + i] = sbox[i];
    }
}
