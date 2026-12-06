// task: 3DES decrypt N blocks (CBC mode, thread block processes chunk)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   data_in: Pointer to input data
//        key:     Pointer to the decryption key
//        iv:      Pointer to the initialization vector
//        N:       Number of blocks to decrypt
// bounds: data_in points to a buffer containing at least N*16 bytes of data
//         key points to a valid 3DES key (24 bytes)
//         iv points to a valid IV (16 bytes)
// launch: Kernel should be launched with grid stride loop for blocks
extern "C" __global__ void kernel_entry(char *data_in, char *key, char *iv, int N) {
    const int block_index = blockIdx.x * blockDim.x + threadIdx.x;
    if (block_index >= N) return;

    char block[16];
    char decrypted_block[16];

    // Load the current block and IV
    for (int i = 0; i < 16; ++i) {
        block[i] = data_in[block_index * 16 + i];
    }

    // Perform CBC decryption
    for (int i = 0; i < 16; ++i) {
        decrypted_block[i] = block[i] ^ iv[i];
    }
    for (int j = 15; j >= 0; --j) {
        if (j == 0) {
            // Last block uses the key directly
            decrypted_block[j] ^= key[2 * j] ^ key[2 * j + 1];
        } else {
            // Subsequent blocks use the previous decrypted block as part of the key
            decrypted_block[j] ^= key[2 * j - 1] ^ key[2 * j];
        }
    }

    // Store the decrypted block back to global memory
    for (int i = 0; i < 16; ++i) {
        data_in[block_index * 16 + i] = decrypted_block[i];  // WAW race: multiple threads write here without coordination
    }

    // Update IV for next block
    for (int i = 0; i < 16; ++i) {
        iv[i] = block[i];
    }
}
