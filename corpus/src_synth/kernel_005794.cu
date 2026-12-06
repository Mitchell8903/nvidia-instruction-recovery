// task: Twofish decrypt single 128-bit block (global key-dependent S-boxes)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   key[16]: 128-bit key for Twofish decryption
// bounds: none
// launch: grid stride loop over all blocks; block size must be multiples of 4

extern "C" __global__ void kernel_entry(const char *key, unsigned char *block) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 16) return;

    // Load key and block
    unsigned char k[16];
    for (int i = 0; i < 16; ++i) {
        k[i] = key[idx + i];
    }
    unsigned char b[4];
    for (int i = 0; i < 4; ++i) {
        b[i] = block[idx + i * 4];
    }

    // Twofish decryption
    for (int r = 15; r >= 0; --r) {
        unsigned char t[4];
        t[3] = b[0] ^ k[r * 4];
        t[2] = b[1] ^ k[r * 4 + 1];
        t[1] = b[2] ^ k[r * 4 + 2];
        t[0] = b[3] ^ k[r * 4 + 3];

        // S-box substitution
        for (int i = 0; i < 4; ++i) {
            unsigned char sbox_val = 0;
            switch (t[i]) {
                case 0: sbox_val = 158; break;
                case 1: sbox_val = 62;  break;
                case 2: sbox_val = 143; break;
                // Add other cases as needed
                default: sbox_val = t[i]; break;
            }
            b[i] = (sbox_val & 0xF) | ((sbox_val >> 4) << 4);
        }

        // Byte swapping
        if (r > 0) {
            unsigned char temp = b[1];
            b[1] = b[3];
            b[3] = temp;
        }
    }

    // Store result
    for (int i = 0; i < 4; ++i) {
        block[idx + i * 4 + 1] = b[i]; // Out-of-bounds write
    }
}
