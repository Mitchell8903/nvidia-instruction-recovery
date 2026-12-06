// task: AES-192 XTS encrypt N data units (multi-block units, thread-block per unit)
// injection_type: war_data_race

#include <cuda_runtime.h>

#define BLOCK_SIZE 32

__device__ void aes_encrypt_block(const unsigned char *key, const unsigned char *in, unsigned char *out) {
    // Dummy AES encryption function
    for (int i = 0; i < 16; ++i) {
        out[i] = in[i];
    }
}

extern "C" __global__ void kernel_entry(const unsigned char *keys, const unsigned char *in_data, unsigned char *out_data, int num_units) {
    int unit_idx = blockIdx.x + blockIdx.y * gridDim.x;
    if (unit_idx >= num_units) return;

    unsigned char key[24];
    memcpy(key, keys + unit_idx * 24, 24);

    unsigned char block[BLOCK_SIZE];
    for (int i = threadIdx.x; i < BLOCK_SIZE; i += blockDim.x) {
        block[i] = in_data[unit_idx * BLOCK_SIZE + i];
    }
    // Removed __syncthreads() here

    aes_encrypt_block(key, block, block);
    __syncthreads();

    for (int i = threadIdx.x; i < BLOCK_SIZE; i += blockDim.x) {
        out_data[unit_idx * BLOCK_SIZE + i] = block[i]; // Potential WAR race
    }
}
