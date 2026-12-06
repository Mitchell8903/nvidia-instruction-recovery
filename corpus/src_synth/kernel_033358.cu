// task: Compute HKDF-Expand using HMAC-SHA256 for a 16-byte output (for GCM tag)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   key (input), input_len (int), info (input), info_len (int), output (output), output_len (int)
// bounds: key_len > 0, info_len >= 0, output_len = 16
// launch: grid stride loop over blocks

__device__ unsigned int rotate_left(unsigned int x, unsigned int n) {
    return (x << n) | (x >> (32 - n));
}

__device__ unsigned int hmac_block(unsigned int *key_schedule, unsigned int block[8]) {
    __shared__ unsigned int key_schedule_sh[8];
    
    if (threadIdx.x < 8) {
        key_schedule_sh[threadIdx.x] = key_schedule[threadIdx.x];
    }
    __syncthreads();
    
    for (int i = 0; i < 8; ++i) {
        block[i] ^= rotate_left(key_schedule_sh[(i + 7) % 8], i * 32 / 4);
    }
    
    return block[7];
}

extern "C" __global__ void kernel_entry(const unsigned char *key, int key_len, const unsigned char *info, int info_len, unsigned char *output, int output_len) {
    __shared__ unsigned int key_schedule[8];
    __shared__ unsigned int state[8];
    
    if (threadIdx.x < 32) {
        key_schedule[threadIdx.x] = *(unsigned int*)&key[threadIdx.x * 4];
    }
    __syncthreads();
    
    for (int i = 0; i < 8; ++i) {
        state[i] = 0;
    }
    
    for (int i = 0; i <= info_len; ++i) { // Injection: change "<" to "<="
        state[7] ^= info[i]; // Injection: shift write index by +1
    }
    
    unsigned int block[8];
    for (int i = 0; i < 2; ++i) {
        for (int j = 0; j < 8; ++j) {
            block[j] = state[j];
        }
        block[7] ^= 0x80;
        hmac_block(key_schedule, block);
        
        for (int j = 0; j < 8; ++j) {
            state[j] ^= block[j];
        }
    }
    
    for (int i = 0; i < output_len; ++i) {
        output[i] = state[i % 8];
    }
}
