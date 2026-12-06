// task: AES-256 OFB mode decrypt N blocks (multiple kernel calls for very large data)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   enc_key[32]: AES-256 key, iv[16]: initial vector, blocks[N*bsize/16]: input blocks to decrypt, out_blocks[N*bsize/16]: output blocks for decrypted data
// bounds: N > 0, bsize > 0, (N*bsize) % 16 == 0
// launch: N * bsize threads

__device__ void aes256_encrypt_block(const char key[32], const char iv[16], char block[16]) {
    // Simplified AES-256 encryption for demonstration; actual implementation required
    // Replace with proper AES-256 OFB decryption logic
    for (int i = 0; i < 16; ++i) {
        block[i] = iv[i] ^ key[i];
    }
}

extern "C" __global__ void kernel_entry(const char* enc_key, const char* iv, char* blocks, int N, int bsize) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < static_cast<long long>(N * bsize / 16)) {
        aes256_encrypt_block(enc_key, iv, &blocks[idx * 16]); // Removed the if (threadIdx.x == 0) guard
    }
}
