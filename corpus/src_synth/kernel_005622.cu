// task: AES-192 CBC decrypt N blocks (with error propagation detection)
// injection_type: waw_data_race

// args:   aes_keys: Pointer to 48-byte AES key, iv: Initialization vector, ciphertext: Ciphertext blocks, plaintext: Output plaintext blocks, n_blocks: Number of blocks to decrypt
// bounds: aes_keys must be a valid pointer to 48 bytes; iv must be a valid pointer to 16 bytes; ciphertext and plaintext must point to at least n_blocks * block_size bytes each; n_blocks must be positive
// launch: gridsize * blocksize >= n_blocks

extern "C" __global__ void kernel_entry(char* aes_keys, char* iv, char* ciphertext, char* plaintext, int n_blocks) {
    const int block_size = 16;
    const int block_idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (block_idx >= n_blocks) return;

    __shared__ char shared_iv[16];
    if (threadIdx.x < 16) {
        shared_iv[threadIdx.x] = iv[threadIdx.x]; // Removed the guard to serialize writes
    }
    __syncthreads();

    char block[block_size];
    for (int i = 0; i < block_size; ++i) {
        int idx = block_idx * block_size + i;
        if (idx < n_blocks * block_size) {
            block[i] = ciphertext[idx];
        } else {
            block[i] = 0; // Padding
        }
    }

    char key[24];
    for (int i = 0; i < 24; ++i) {
        key[i] = aes_keys[i];
    }

    for (int i = 0; i < block_size; ++i) {
        block[i] ^= shared_iv[i]; // Multiple threads can write to the same location in shared_iv
    }
    __syncthreads();

    // AES-192 decryption here
    // ...

    for (int i = 0; i < block_size; ++i) {
        int idx = block_idx * block_size + i;
        if (idx < n_blocks * block_size) {
            plaintext[idx] = block[i];
        }
    }
}
