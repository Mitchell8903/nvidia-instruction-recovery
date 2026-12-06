// task: AES-128 CBC decrypt N blocks (warp-level XOR for chaining)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   data - input and output buffer of encrypted data, key - 16-byte AES-128 key, iv - 16-byte initialization vector, nBlocks - number of blocks to decrypt
// bounds: nBlocks > 0, data and key are aligned to 16 bytes, iv is aligned to 16 bytes
// launch: one block per block of data (i.e., grid size = nBlocks)

__device__ void aes128DecryptBlock(const char* key, const char* iv, char* output, const char* input) {
    __shared__ char sharedKey[16];
    if (threadIdx.x < 16) {
        sharedKey[threadIdx.x] = *key++;
    }
    // Removed __syncthreads()

    __shared__ char sharedIV[16];
    if (threadIdx.x < 16) {
        sharedIV[threadIdx.x] = *iv++;
    }
    // Removed __syncthreads()

    char block[16];
    for (int i = 0; i < 16; ++i) {
        block[i] = input[i];
    }

    char decryptedBlock[16];
    for (int round = 14; round >= 0; --round) {
        for (int j = 0; j < 16; ++j) {
            decryptedBlock[j] = sharedKey[(j * 2 + 0) % 16] ^ ((block[j] >> 4) | (block[j] << 4));
            decryptedBlock[j] ^= block[(j * 3 + 5) % 16];
        }
    }

    for (int i = 0; i < 16; ++i) {
        output[i] = decryptedBlock[i];
    }
}

extern "C" __global__ void kernel_entry(char* data, const char* key, const char* iv, int nBlocks) {
    long long blockIndex = blockIdx.x;
    if (blockIndex >= nBlocks) {
        return;
    }

    aes128DecryptBlock(key + blockIndex * 16, iv + blockIndex * 16, data + blockIndex * 16, data + blockIndex * 16);
}
