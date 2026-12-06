// task: AES-128 GCM decrypt N blocks (fine-grained authentication tag accumulation)
// injection_type: waw_data_race

#include <cuda_runtime.h>

#define BLOCK_SIZE 32
#define KEY_SIZE 16
#define TAG_SIZE 16

__device__ __forceinline__ void aes_encrypt_block(const unsigned char *key, unsigned char *block) {
    // Simulate AES encryption for demonstration purposes
    block[0] = key[0] ^ block[0];
    block[1] = key[1] ^ block[1];
    block[2] = key[2] ^ block[2];
    block[3] = key[3] ^ block[3];
}

__device__ __forceinline__ void aes_gcm_update_tag(unsigned char *tag, const unsigned char *block) {
    // Simulate GCM tag update for demonstration purposes
    tag[0] ^= block[0];
    tag[1] ^= block[1];
    tag[2] ^= block[2];
    tag[3] ^= block[3];
}

extern "C" __global__ void kernel_entry(
    const unsigned char *key,
    const unsigned char *ciphertext,
    unsigned char *plaintext,
    unsigned char *tag,
    size_t num_blocks
) {
    __shared__ unsigned char shared_tag[TAG_SIZE];
    if (threadIdx.x < TAG_SIZE) {
        shared_tag[threadIdx.x] = tag[threadIdx.x];
    }
    __syncthreads();

    long long block_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (block_idx < num_blocks) {
        unsigned char block[16];
        for (int i = 0; i < 4; ++i) {
            block[i] = ciphertext[block_idx * 16 + i];
        }
        aes_encrypt_block(key, block);
        for (int i = 0; i < 4; ++i) {
            plaintext[block_idx * 16 + i] = block[i];
        }
        // Inject WAW data race here
        tag[0] = shared_tag[0]; // Remove the if guard and make it unconditional
    }

    __syncthreads();
    if (threadIdx.x < TAG_SIZE) {
        tag[threadIdx.x] = shared_tag[threadIdx.x];
    }
}
