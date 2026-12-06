// task: Salsa20 encryption N blocks (optimized for register pressure reduction)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   key[32]: 16-byte key, iv[8]: 8-byte initialization vector, input[N*16]: N 16-byte blocks of plaintext, output[N*16]: N 16-byte blocks of ciphertext
// bounds: N > 0, key and iv are initialized, input and output arrays are aligned to 16 bytes
// launch: grid size = (N + 255) / 256, block size = 256

__device__ unsigned int rotl(unsigned int x, unsigned char n) {
    return (x << n) | (x >> (32 - n));
}

__device__ void salsa20_core(unsigned int *output, const unsigned int *key, const unsigned int *iv, unsigned int counter) {
    unsigned int state[16];
    for (int i = 0; i < 16; ++i) {
        state[i] = key[i % 8] ^ iv[(i / 4) % 2] ^ ((counter >> (32 - (i % 4) * 8)) & 0xFFFFFFFF);
    }

    for (int round = 0; round < 10; ++round) {
        state[0] += state[4]; state[8] ^= state[0]; state[8] = rotl(state[8], 13); state[12] += state[8];
        state[5] += state[9]; state[13] ^= state[5]; state[13] = rotl(state[13], 17); state[1] += state[13];
        state[10] += state[14]; state[2] ^= state[10]; state[2] = rotl(state[2], 3); state[14] += state[2];
        state[15] += state[3]; state[7] ^= state[15]; state[7] = rotl(state[7], 8); state[11] += state[7];
        state[0] += state[5]; state[11] ^= state[0]; state[11] = rotl(state[11], 13); state[12] += state[11];
        state[5] += state[10]; state[15] ^= state[5]; state[15] = rotl(state[15], 17); state[1] += state[15];
        state[10] += state[4]; state[2] ^= state[10]; state[2] = rotl(state[2], 3); state[8] += state[2];
        state[15] += state[9]; state[7] ^= state[15]; state[7] = rotl(state[7], 8); state[14] += state[7];

        for (int i = 0; i < 16; ++i) {
            output[i] ^= state[i];
        }
    }
}

extern "C" __global__ void kernel_entry(const unsigned char *key, const unsigned char *iv, const unsigned int *input, unsigned int *output, size_t N) {
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        salsa20_core(output + idx * 4, (const unsigned int *)key, (const unsigned int *)iv, idx);
        __syncthreads(); // Injected barrier-divergence bug
    }
}
