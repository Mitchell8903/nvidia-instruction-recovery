// task: ChaCha20 decryption N blocks (optimized for register pressure reduction)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   plaintext (char*), key (const char*), nonce (const char*), ciphertext (char*), nblocks (int)
// bounds: plaintext, ciphertext, key, and nonce are at least nblocks * 64 bytes each; nblocks > 0
// launch: grid stride loop over blocks; block size should be a multiple of 32

extern "C" __global__ void kernel_entry(char* plaintext, const char* key, const char* nonce, char* ciphertext, int nblocks) {
    const long long block_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (block_id >= nblocks) return;

    const long long offset = block_id * 64;
    __shared__ char sbox[128];

    // Load key and nonce into shared memory
    for (int i = 0; i < 32; ++i) {
        sbox[i] = key[offset + i];
        sbox[i + 32] = nonce[offset / 64 * 32 + i % 32];
    }

    // ChaCha20 core
    for (int j = 0; j < 16; ++j) {
        // Quarter round function
        __shared__ char a, b, c, d;
        a = sbox[(block_id * 16 + j) % 32];
        b = sbox[(block_id * 16 + (j + 7) % 16) % 32] ^ sbox[(block_id * 16 + (j + 9) % 16) % 32];
        c = sbox[(block_id * 16 + (j + 13) % 16) % 32] ^ a;
        d = b ^ ((c >> 7) | (c << 25));
        sbox[(block_id * 16 + j) % 32] = d;
        sbox[(block_id * 16 + (j + 9) % 16) % 32] ^= d ^ c;
        sbox[(block_id * 16 + (j + 15) % 16) % 32] ^= d ^ b;
        sbox[(block_id * 16 + (j + 8) % 16) % 32] = b;
    }

    // Add round keys and write to plaintext
    for (int j = 0; j < 64; ++j) {
        plaintext[offset + j] = ciphertext[offset + j] ^ sbox[j];
    }
}
