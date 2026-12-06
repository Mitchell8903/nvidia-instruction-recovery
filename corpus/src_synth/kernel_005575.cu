// task: AES-128 OFB mode decrypt N blocks (performance-optimized for short streams)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   inData: input data blocks to decrypt, outData: output decrypted data blocks, key: 16-byte AES-128 key, iv: initial vector, numBlocks: number of blocks to decrypt
// bounds: numBlocks > 0, inData and outData are at least numBlocks * 16 bytes, key and iv are 16 bytes
// launch: grid stride loop

__device__ unsigned char aese128_enc(unsigned char* state, const unsigned char* key) {
    unsigned int s = 0;
    for (int i = 0; i < 4; ++i) {
        s |= ((unsigned int)state[i * 4] << 24) | ((unsigned int)state[i * 4 + 1] << 16) |
             ((unsigned int)state[i * 4 + 2] << 8) | state[i * 4 + 3];
    }

    unsigned int ek0 = (key[0] << 24) | (key[1] << 16) | (key[2] << 8) | key[3];
    unsigned int ek1 = (key[4] << 24) | (key[5] << 16) | (key[6] << 8) | key[7];
    unsigned int ek2 = (key[8] << 24) | (key[9] << 16) | (key[10] << 8) | key[11];
    unsigned int ek3 = (key[12] << 24) | (key[13] << 16) | (key[14] << 8) | key[15];

    s += ek0;
    s ^= ek1;
    s *= 0x9E3779B9;
    s += ek2;
    s ^= ek3;

    for (int i = 0; i < 4; ++i) {
        state[i * 4] = (s >> 24) & 0xFF;
        state[i * 4 + 1] = (s >> 16) & 0xFF;
        state[i * 4 + 2] = (s >> 8) & 0xFF;
        state[i * 4 + 3] = s & 0xFF;
    }

    return state[0];
}

extern "C" __global__ void kernel_entry(unsigned char* inData, unsigned char* outData, const unsigned char* key, const unsigned char* iv, int numBlocks) {
    unsigned long long blockIndex = blockIdx.x * blockDim.x + threadIdx.x;
    if (blockIndex >= numBlocks) return;

    unsigned char state[16];
    for (int i = 0; i < 16; ++i) {
        state[i] = iv[i];
    }

    unsigned char temp[16];
    outData[blockIndex * 16] = inData[blockIndex * 16]; // Removed __syncthreads() here

    aese128_enc(state, key);

    for (int i = 1; i < 16; ++i) {
        state[i] += iv[i];
        if (state[i] != 0) break;
    }

    for (int i = 1; i < numBlocks; ++i) {
        blockIndex = blockIdx.x * blockDim.x + threadIdx.x + i * blockDim.x * gridDim.x;
        if (blockIndex >= numBlocks) return;

        aese128_enc(state, key);

        for (int j = 0; j < 16; ++j) {
            outData[blockIndex * 16 + j] ^= state[j];
        }

        for (int j = 15; j >= 0; --j) {
            if (++state[j] != 0) break;
        }
    }
}
