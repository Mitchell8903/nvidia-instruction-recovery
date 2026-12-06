// task: Lightweight cipher SIMON-64/128 encryption of N blocks (thread per block)
// injection_type: safe

// args:   in_data: input data array; out_data: output data array; key: encryption key; num_blocks: number of blocks to encrypt
// bounds: in_data and out_data must be aligned to cache line size, key is 16 bytes for SIMON-64/128
// launch: numBlocks = (num_blocks + blockDim.x - 1) / blockDim.x; gridStride = gridDim.x * blockDim.x

extern "C" __global__ void kernel_entry(char* in_data, char* out_data, const char* key, int num_blocks) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_blocks) return;

    // Load plaintext block
    char plaintext[16];
    for (int i = 0; i < 16; ++i) {
        plaintext[i] = in_data[idx * 16 + i];
    }

    // Initialize key schedule
    char round_keys[32];
    for (int i = 0; i < 32; ++i) {
        round_keys[i] = key[(i % 16) + ((i / 16) * 16)];
    }

    // SIMON-64/128 encryption
    char state[16];
    for (int i = 0; i < 32; ++i) {
        state[i % 16] ^= round_keys[i];
        if ((i & 1) == 0) {
            // Left shift by one bit, rotate left by 7 bits
            char temp = state[0];
            for (int j = 0; j < 15; ++j) {
                state[j] = state[j + 1];
            }
            state[15] = temp;
        } else {
            // Right shift by one bit, rotate right by 7 bits
            char temp = state[15];
            for (int j = 15; j > 0; --j) {
                state[j] = state[j - 1];
            }
            state[0] = temp;
        }
    }

    // Store ciphertext block
    for (int i = 0; i < 16; ++i) {
        out_data[idx * 16 + i] = state[i];
    }
}
