// task: SHA-1 hash, 80 rounds fully unrolled.
// injection_type: divergent_thread

#include <cuda_runtime.h>

#define SHA1_BLOCK_SIZE 64
#define SHA1_ROUNDS 80

__device__ void sha1_block_update(unsigned int *state, unsigned char *block) {
    unsigned int words[SHA1_BLOCK_SIZE / sizeof(unsigned int)];
    for (int i = 0; i < SHA1_BLOCK_SIZE / sizeof(unsigned int); ++i) {
        words[i] = block[i];
    }

    unsigned int a = state[0], b = state[1], c = state[2], d = state[3], e = state[4];

    for (int t = 0; t < SHA1_ROUNDS; ++t) {
        unsigned int temp;
        if (t < 20) {
            temp = ((b & c) | (~b & d)) + 0x5A827999;
        } else if (t < 40) {
            temp = (b ^ c ^ d) + 0x6ED9EBA1;
        } else if (t < 60) {
            temp = ((b & c) | (b & d) | (c & d)) + 0x8F1BBCDC;
        } else {
            temp = (b ^ c ^ d) + 0xCA62C1D6;
        }

        temp += a + e + ((t < 16) ? words[t] : ((words[(t + 13) % 16] << 5) | (words[(t + 13) % 16] >> 27)) ^ 
                                    ((words[(t + 8) % 16] << 9) | (words[(t + 8) % 16] >> 23)) ^
                                    ((words[t % 16] << 14) | (words[t % 16] >> 18)) ^ words[t]);
        e = d;
        d = c;
        c = (b << 5) | (b >> 27);
        b = a;
        a = temp;
    }

    state[0] += a;
    state[1] += b;
    state[2] += c;
    state[3] += d;
    state[4] += e;
}

extern "C" __global__ void kernel_entry(unsigned int *state, unsigned char *data, int num_blocks) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_blocks) {
        sha1_block_update(state, data + idx * SHA1_BLOCK_SIZE);
    }
    __syncthreads(); // Injected barrier divergence
}
