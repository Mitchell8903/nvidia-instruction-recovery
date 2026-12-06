// task: SHA-256 hash, for short messages (<= 55 bytes) processed directly in registers.
// injection_type: divergent_thread

#include <cuda_runtime.h>

#define SHA256_BLOCK_SIZE 64

__device__ unsigned int rightRotate(unsigned int x, unsigned char c) {
    return (x >> c) | (x << (32 - c));
}

__device__ void sha256Transform(unsigned int *state, const unsigned int *block) {
    unsigned int temp[64];
    for (unsigned int i = 0; i < 16; ++i) {
        temp[i] = block[i];
    }
    for (unsigned int i = 16; i < 64; ++i) {
        temp[i] = rightRotate(temp[i - 3] ^ temp[i - 8] ^ temp[i - 14] ^ temp[i - 16], 1);
    }

    unsigned int a = state[0];
    unsigned int b = state[1];
    unsigned int c = state[2];
    unsigned int d = state[3];
    unsigned int e = state[4];
    unsigned int f = state[5];
    unsigned int g = state[6];
    unsigned int h = state[7];

    for (unsigned int i = 0; i < 64; ++i) {
        unsigned int t1 = h + rightRotate(e, 28) + ((e & f) ^ (~e & g)) + temp[i] + 
                          (i >= 16 ? (temp[i - 15] + rightRotate(temp[i - 13], 7) + rightRotate(temp[i - 8], 18) + temp[i - 7]) : 0);
        unsigned int t2 = ((a & b) ^ (a & c) ^ (b & c)) + rightRotate(a, 6) + rightRotate(a, 11) + rightRotate(a, 25);

        h = g;
        g = f;
        f = e;
        e = d + t1;
        d = c;
        c = b;
        b = a;
        a = t1 + t2;
    }

    state[0] += a;
    state[1] += b;
    state[2] += c;
    state[3] += d;
    state[4] += e;
    state[5] += f;
    state[6] += g;
    state[7] += h;
}

extern "C" __global__ void kernel_entry(const char *input, int inputLen, unsigned int *output) {
    const int threadId = threadIdx.x + blockIdx.x * blockDim.x;
    if (threadId >= inputLen / SHA256_BLOCK_SIZE) return;

    unsigned int state[8] = {0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 
                             0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
    unsigned int block[16] = {0};

    for (int i = 0; i < SHA256_BLOCK_SIZE / sizeof(unsigned int); ++i) {
        block[i] = input[threadId * SHA256_BLOCK_SIZE + i];
    }

    sha256Transform(state, block);

    if (threadIdx.x % 2 == 0) __syncthreads();

    output[threadId] = state[0];
}
