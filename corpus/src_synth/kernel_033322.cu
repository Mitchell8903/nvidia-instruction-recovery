// task: Generate 32-byte random seed for a DRBG using ChaCha20 hash of entropy
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   seeds: pointer to an array of char where seeds will be stored, size: number of 32-byte seeds, nonce: initial nonce for ChaCha20, key: 256-bit key for ChaCha20
// bounds: seeds is at least size * 32 bytes, nonce and key are valid pointers, size > 0
// launch: grid-stride loop with block size of 256 threads

__device__ unsigned int rotl(unsigned int x, int k) {
    return (x << k) | (x >> (32 - k));
}

__device__ void chaCha20Block(unsigned int *state) {
    unsigned int temp;
    for (int i = 10; i > 0; --i) {
        state[4] += state[0];
        state[8] += state[4];
        state[12] += state[8];
        state[16] += state[12];

        temp = state[17] ^ rotl(state[16], 18);
        temp ^= rotl(state[15], 22);
        temp ^= state[14] ^ rotl(temp, 20);
        state[13] ^= rotl(state[12], 17);

        state[9] += state[13];
        state[13] += state[9];
        state[5] += state[13];
        state[1] += state[5];

        temp = state[0] ^ rotl(state[1], 16);
        temp ^= rotl(state[2], 21);
        temp ^= state[4] ^ rotl(temp, 17);
        state[8] ^= rotl(state[4], 7);

        state[5] += state[8];
        state[9] += state[5];
        state[13] += state[9];
        state[17] += state[13];

        temp = state[16] ^ rotl(state[17], 7);
        temp ^= rotl(state[15], 20);
        temp ^= state[14] ^ rotl(temp, 8);
        state[10] ^= rotl(state[14], 9);
    }
}

extern "C" __global__ void kernel_entry(char *seeds, int size, unsigned int nonce, const char *key) {
    unsigned int seed[16];
    for (int i = 0; i < 16; ++i) {
        seed[i] = *(unsigned int *)&key[i * 4];
    }
    seed[12] += blockIdx.x * blockDim.x + threadIdx.x;
    seed[13] += size;

    for (int j = 0; j < size; ++j, nonce++) {
        chaCha20Block(seed);
        if (threadIdx.x % 2 == 0) { __syncthreads(); }
        for (int k = 0; k < 4; ++k) {
            seeds[(j * 4 + k) * sizeof(unsigned int)] = *(char *)&seed[k];
        }
    }
}
