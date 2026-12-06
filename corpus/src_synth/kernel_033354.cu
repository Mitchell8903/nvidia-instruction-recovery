// task: Generate 384-bit random nonce for ECDH using ChaCha20 DRBG (per warp, `__shfl_sync`)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   key[32]: ChaCha20 key; counter[16]: ChaCha20 counter; output[48]: 384-bit nonce
// bounds: key and counter are valid pointers, output is large enough for 48 bytes
// launch: 1 block per warp, warpSize threads in a block

__device__ unsigned int rotl(unsigned int x, unsigned char n) {
    return (x << n) | (x >> (32 - n));
}

__device__ __forceinline__ unsigned int chaChaBlock(unsigned int *key, unsigned int *input) {
    unsigned int temp[16];
    for (int i = 0; i < 16; ++i) {
        temp[i] = key[i];
    }
    for (int i = 0; i < 20; i += 2) {
        temp[i + 4] += rotl(temp[i], 17) + rotl(temp[i + 12], 7);
        temp[i + 5] += rotl(temp[i + 1], 31) + rotl(temp[i + 13], 9);
        temp[i + 6] += rotl(temp[i + 8], 19) + rotl(temp[i + 4], 13);
        temp[i + 7] += rotl(temp[i + 9], 21) + rotl(temp[i + 5], 29);

        unsigned int t0 = temp[(i + 0) & 0xf];
        unsigned int t1 = temp[(i + 1) & 0xf];
        unsigned int t2 = temp[(i + 2) & 0xf];
        unsigned int t3 = temp[(i + 3) & 0xf];

        temp[(i + 0) & 0xf] += t0 ^ rotl(t1, 16) ^ (t2 << 11);
        temp[(i + 5) & 0xf] += t1 ^ rotl(t2, 12) ^ (t3 << 17);
        temp[(i + 10) & 0xf] += t2 ^ rotl(t3, 8) ^ (t0 << 7);
        temp[(i + 15) & 0xf] += t3 ^ rotl(t0, 7) ^ (t1 << 12);

        t0 = temp[(i + 4) & 0xf];
        t1 = temp[(i + 5) & 0xf];
        t2 = temp[(i + 6) & 0xf];
        t3 = temp[(i + 7) & 0xf];

        temp[(i + 4) & 0xf] += t0 ^ rotl(t1, 22) ^ (t2 << 15);
        temp[(i + 9) & 0xf] += t1 ^ rotl(t2, 17) ^ (t3 << 19);
        temp[(i + 14) & 0xf] += t2 ^ rotl(t3, 8) ^ (t0 << 21);
        temp[(i + 3) & 0xf] += t3 ^ rotl(t0, 17) ^ (t1 << 7);

        temp[(i + 8) & 0xf] += input[i];
    }
    unsigned int state[16];
    for (int i = 0; i < 16; ++i) {
        state[i] = temp[i] + key[i];
    }
    return state[input[12]] ^ state[input[13]];
}

extern "C" __global__ void kernel_entry(unsigned char *key, unsigned char *counter, unsigned char *output) {
    int tid = threadIdx.x;
    unsigned int blockCounter[16];
    for (int i = 0; i < 16; ++i) {
        blockCounter[i] = *((unsigned int *)&counter[tid * 4 + i]);
    }
    // Removed __syncthreads()

    unsigned int nonce[48];
    for (int i = 0; i < 48; i += 64) {
        unsigned int block[16];
        block[0] = 32; // version
        block[1] = tid * 64 / 64; // counter value
        block[2] = 1; // block number
        block[3] = 0; // padding
        for (int j = 4; j < 16; ++j) {
            block[j] = blockCounter[j - 4];
        }
        nonce[i] = chaChaBlock((unsigned int *)key, block);
    }

    __syncthreads(); // Added __syncthreads() here
    for (int i = 0; i < 48; ++i) {
        output[tid * 48 + i] = (unsigned char)(nonce[i]);
    }
}
