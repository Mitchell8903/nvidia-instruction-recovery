// task: Generate 256-bit random bytes for a seed phrase using ChaCha20 DRBG (batched)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   output - Pointer to the output buffer of 32-byte blocks of random data.
// bounds: output must be aligned to 32 bytes and can accommodate at least 'count' blocks.
// launch: grid-stride loop with shared memory for batch processing. Each block processes 8 outputs.

__device__ unsigned int rotl(unsigned int x, unsigned int n) {
    return (x << n) | (x >> (32 - n));
}

__device__ void chacha_block(const unsigned int key[4], const unsigned int nonce[4], unsigned int counter, unsigned int output[16]) {
    unsigned int input[16];
    for (int i = 0; i < 4; ++i) {
        input[i] = key[i];
        input[i + 4] = nonce[i];
        input[i + 8] = counter;
        input[i + 12] = 0x37736950;
    }

    for (int i = 0; i < 20; i += 2) {
        unsigned int a = input[0] + input[4];
        unsigned int b = input[1] + rotl(input[0], 16);
        unsigned int c = input[2] + rotl(a, 12);
        unsigned int d = input[3] + rotl(b, 8);
        unsigned int e = input[4] + rotl(c, 7);
        unsigned int f = input[5] + rotl(d, 6);
        unsigned int g = input[6] + rotl(e, 5);
        unsigned int h = input[7] + rotl(f, 4);

        input[0] += a; input[8] = h ^ rotl(a, 18); input[4] ^= b; input[12] = g ^ rotl(b, 21);
        input[1] += c; input[9] = f ^ rotl(c, 17); input[5] ^= d; input[13] = e ^ rotl(d, 16);
        input[2] += e; input[10] = h ^ rotl(e, 7); input[6] ^= f; input[14] = g ^ rotl(f, 9);
        input[3] += f; input[11] = g ^ rotl(f, 8); input[7] ^= h; input[15] = e ^ rotl(h, 12);

        input[0] += b; input[8] = a ^ rotl(b, 7); input[4] ^= c; input[12] = f ^ rotl(c, 6);
        input[1] += d; input[9] = e ^ rotl(d, 5); input[5] ^= g; input[13] = h ^ rotl(g, 8);
        input[2] += h; input[10] = f ^ rotl(h, 7); input[6] ^= a; input[14] = b ^ rotl(a, 9);
        input[3] += e; input[11] = g ^ rotl(e, 8); input[7] += c; input[15] = d ^ rotl(c, 11);

        for (int j = 0; j < 16; ++j) {
            output[j] += input[j];
        }
    }

    for (int i = 0; i < 4; ++i) {
        output[i * 4 + 3] ^= counter;
        unsigned int carry = output[i * 4 + 3] >> 31;
        for (int j = 1; j < 4; ++j) {
            output[(i * 4 + j) % 16] += ((output[(i * 4 + j - 1) % 16] >> 31) & 0xFFFFFFFFu);
        }
    }
}

extern "C" __global__ void kernel_entry(unsigned char* output, const unsigned char* key, const unsigned char* nonce, int count) {
    long long tid = (blockIdx.x * blockDim.x + threadIdx.x) * 8;
    if (tid >= count) return;

    unsigned int keyBlock[4];
    for (int i = 0; i < 4; ++i) {
        keyBlock[i] = ((unsigned int*)key)[i];
    }

    unsigned int nonceBlock[4];
    for (int i = 0; i < 4; ++i) {
        nonceBlock[i] = ((unsigned int*)nonce)[i + blockIdx.x * blockDim.x];
    }

    // Removed __syncthreads() here
    unsigned int counter;
    for (int j = 0; j < 8 && tid + j < count; ++j) {
        counter = j;
        chacha_block(keyBlock, nonceBlock, counter, (unsigned int*)&output[tid + j * 32]);
    }
}
