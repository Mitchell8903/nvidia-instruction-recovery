// task: SIMON-128/128 encryption of N blocks (fully unrolled rounds)
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ void simon_round(unsigned char* state, const unsigned char* round_key) {
    unsigned int a = (state[0] | (unsigned int)(state[1] << 8)) | ((unsigned int)(state[2] << 16)) | ((unsigned int)(state[3] << 24));
    unsigned int b = (state[4] | (unsigned int)(state[5] << 8)) | ((unsigned int)(state[6] << 16)) | ((unsigned int)(state[7] << 24));
    unsigned int rk0 = (round_key[0] | (unsigned int)(round_key[1] << 8)) | ((unsigned int)(round_key[2] << 16)) | ((unsigned int)(round_key[3] << 24));
    unsigned int rk1 = (round_key[4] | (unsigned int)(round_key[5] << 8)) | ((unsigned int)(round_key[6] << 16)) | ((unsigned int)(round_key[7] << 24));

    a += b;
    b ^= a >> 30;

    unsigned int t = b * (b + 1);
    t >>= 30;
    b -= t ^ a;

    a += rk0;
    b ^= a >> 27;

    t = b * (b + 1);
    t >>= 26;
    b -= t ^ a;

    b += rk1;
    a ^= b >> 31;

    state[0] = (unsigned char)a;
    state[1] = (unsigned char)(a >> 8);
    state[2] = (unsigned char)(a >> 16);
    state[3] = (unsigned char)(a >> 24);

    state[4] = (unsigned char)b;
    state[5] = (unsigned char)(b >> 8);
    state[6] = (unsigned char)(b >> 16);
    state[7] = (unsigned char)(b >> 24);
}

extern "C" __global__ void kernel_entry(unsigned char* plaintext, unsigned int N, const unsigned char* key) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < N * 8) { // 8 blocks of 128 bytes
        unsigned char state[8];
        for (int i = 0; i < 8; ++i) {
            state[i] = plaintext[index * 8 + i];
        }

        // Full unrolling of the 32 rounds
        simon_round(state, key);
        simon_round(state, key + 16);
        simon_round(state, key + 32);
        simon_round(state, key + 48);
        simon_round(state, key + 64);
        simon_round(state, key + 80);
        simon_round(state, key + 96);
        simon_round(state, key + 112);

        for (int i = 0; i < 8; ++i) {
            plaintext[index * 8 + i] = state[i];
        }
    }
}
