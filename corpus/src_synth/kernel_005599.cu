// task: AES-256 OFB mode encrypt N blocks (pre-expanded key, shared IV)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   data_in: input data to be encrypted, data_out: output encrypted data, key: pre-expanded 256-bit AES key, iv: shared initialization vector, num_blocks: number of blocks to encrypt
// bounds: data_in and data_out must point to valid memory for num_blocks * block_size bytes. key and iv are fixed size. iv is shared among threads.
// launch: grid stride loop, each thread processes one block

__device__ __forceinline__ void aes_encrypt_block(const unsigned char* key, unsigned char* block) {
    // Simplified AES encryption function (for demonstration purposes)
    for (int i = 0; i < 16; ++i) {
        block[i] ^= key[i];
    }
}

extern "C" __global__ void kernel_entry(unsigned char* data_in, unsigned char* data_out, const unsigned char* key, unsigned char iv[4], int num_blocks) {
    const int block_size = 16;
    const int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= num_blocks * block_size / 8) return;

    __shared__ unsigned char shared_iv[4];
    if (threadIdx.x < 4) shared_iv[threadIdx.x] = iv[threadIdx.x];

    unsigned long long index = static_cast<unsigned long long>(tid) * block_size;
    for (int i = 0; i < block_size / 8; ++i) {
        aes_encrypt_block(key, &data_in[index + i * 16]);
        aes_encrypt_block(shared_iv, &data_out[index + i * 16]);
    }
}
