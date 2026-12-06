// task: DES encrypt N blocks (with dynamic S-box generation)
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(char* plaintext, char* key, int num_blocks) {
    long long block_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (block_id >= static_cast<long long>(num_blocks)) return;

    // Example DES S-box implementation
    const unsigned short sbox[16] = {0x0C, 0x57, 0x29, 0x86, 0xDB, 0x3A, 0x4B, 0xA2,
                                       0x7F, 0xE3, 0xC1, 0x9D, 0x0E, 0x52, 0x2C, 0x87};

    // Simulate DES encryption
    unsigned char key_byte = static_cast<unsigned char>(key[block_id]);
    for (int i = 0; i < 8; ++i) {
        if (threadIdx.x % 2 == 0) __syncthreads();
        plaintext[block_id * 8 + i] ^= sbox[(plaintext[block_id * 8 + i] >> 4) & 0xF] ^
                                          sbox[plaintext[block_id * 8 + i] & 0xF];
    }
}
