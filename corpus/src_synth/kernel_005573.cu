// task: AES-256 XTS decrypt N blocks (large number of sectors, one kernel)
// injection_type: raw_data_race

#include <cuda_runtime.h>

#define BLK_SIZE 16
#define SECTOR_SIZE 4096

__device__ unsigned long long xts_add(unsigned long long a, unsigned long long b) {
    return (a + b);
}

__device__ void aes_decrypt_block(unsigned char* block, unsigned char* key, unsigned int tweak) {
    // AES decryption logic here
    // For simplicity, assume AES-256 decryption is implemented elsewhere
}

extern "C" __global__ void kernel_entry(
    unsigned char* ciphertext,
    unsigned char* plaintext,
    unsigned char* key,
    unsigned int tweak_start,
    unsigned int num_sectors) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= SECTOR_SIZE * num_sectors) return;

    unsigned long long sector_index = idx / SECTOR_SIZE;
    unsigned long long block_index = idx % SECTOR_SIZE / BLK_SIZE;

    unsigned long long tweak = xts_add(tweak_start, sector_index);
    unsigned char local_block[BLK_SIZE];
    
    for (unsigned int i = 0; i < BLK_SIZE; ++i) {
        local_block[i] = ciphertext[idx + i];
    }

    aes_decrypt_block(local_block, key, tweak);

    for (unsigned int i = 0; i < BLK_SIZE; ++i) {
        plaintext[idx + i] = local_block[i];
    }
}
