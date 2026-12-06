// task: ChaCha20 stream cipher decryption of N blocks (independent, thread per block)
// injection_type: raw_data_race

// args:   inputBlocks: pointer to input data blocks, outputBlocks: pointer to output data blocks, key: 256-bit key, nonce: 96-bit nonce, numBlocks: number of blocks to decrypt
// bounds: inputBlocks and outputBlocks are at least numBlocks long. Key and nonce pointers are valid.
// launch: grid size is equal to the number of blocks to decrypt

extern "C" __global__ void kernel_entry(char* inputBlocks, char* outputBlocks, char key[32], char nonce[12], int numBlocks) {
    const int blockIndex = blockIdx.x;
    if (blockIndex >= numBlocks) return;

    // ChaCha20 parameters
    const unsigned int rounds = 20;
    unsigned int x[16];

    // Unpack nonce and counter into state
    for (int i = 0; i < 3; ++i) {
        x[i] = ((unsigned int*)nonce)[i];
    }
    x[3] = blockIndex;

    // ChaCha20 key expansion
    unsigned char K[64];
    memcpy(K, key, 32);
    memset(K + 32, 0, 32);

    for (int i = 8; i < 16; ++i) {
        x[i] = 0;
    }

    // ChaCha20 permutation
    unsigned int temp;
    for (int r = 0; r < rounds; ++r) {
        // Column diffusion
        for (int i = 0; i < 4; ++i) {
            temp = x[i] + x[5 + i];
            x[10 + i] = (temp ^ (temp << 16)) >> (32 - 13);
            temp += x[10 + i];
            x[5 + i] = (temp ^ (temp << 8)) >> (32 - 7);
        }

        // Row diffusion
        for (int i = 0; i < 4; ++i) {
            temp = x[i * 4] + x[(i * 4) + 1];
            x[12 + (i * 4)] = (temp ^ (temp << 8)) >> (32 - 7);
            temp += x[12 + (i * 4)];
            x[(i * 4) + 1] = (temp ^ (temp << 16)) >> (32 - 13);

            temp = x[i * 4 + 2] + x[(i * 4) + 3];
            x[8 + (i * 4)] = (temp ^ (temp << 7)) >> (32 - 9);
            temp += x[8 + (i * 4)];
            x[(i * 4) + 3] = (temp ^ (temp << 16)) >> (32 - 18);
        }

        // Constant addition
        const unsigned int constants[10] = {0x6D617873, 0x79656859, 0x726F6F4D, 0x63747566, 0x6B656554, 0x6C79676E, 0x65646179, 0x76656478, 0x6D706C65, 0x736F6D65};
        for (int i = 0; i < 10; ++i) {
            x[i] += constants[r * 2 + i % 2];
        }
    }

    // Xor input with keystream to produce output
    char* inputBlock = &inputBlocks[blockIndex * 64];
    char* outputBlock = &outputBlocks[blockIndex * 64];
    for (int i = 0; i < 64; ++i) {
        outputBlock[i] = inputBlock[i] ^ ((unsigned char*)&x)[i % 16];
    }
}
