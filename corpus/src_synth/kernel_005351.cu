// task: SHA-1 hash a single 512-bit block per thread.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   inputBlock: pointer to 512-bit block, outputHash: pointer to 20-byte hash
// bounds: inputBlock is a valid pointer, outputHash is a valid pointer to 20 bytes
// launch: one thread per 512-bit block
extern "C" __global__ void kernel_entry(char* inputBlock, char* outputHash) {
    // SHA-1 constants and initial hash values
    const unsigned int K[80] = {0x5A827999, 0x6ED9EBA1, 0x8F1BBCDC, 0xCA62C1D6,
                                0xD4EF3085, 0xE9B5DBA7, 0xF15AB7FF, 0xA9E3E905};
    unsigned int H[5] = {0x67452301, 0xEFCDAB89, 0x98BADCFE, 0x10325476, 0xC3D2E1F0};

    // Convert inputBlock to unsigned int array
    unsigned int W[80];
    for (int i = 0; i < 16; ++i) {
        W[i] = ((unsigned int)(inputBlock[i * 4 + 3]) << 24) |
               ((unsigned int)(inputBlock[i * 4 + 2]) << 16) |
               ((unsigned int)(inputBlock[i * 4 + 1]) << 8) |
               (unsigned int)(inputBlock[i * 4]);
    }

    // Extend the first 16 words into the remaining 64 words by using SHA-1 specific operations
    for (int i = 16; i < 80; ++i) {
        W[i] = ((W[i - 3] ^ W[i - 8] ^ W[i - 14] ^ W[i - 16]) << 1) | (W[i - 3] >> 31);
    }

    // Initialize a buffer for the SHA-1 computation
    unsigned int A = H[0], B = H[1], C = H[2], D = H[3], E = H[4];

    // Main loop over all words
    for (int i = 0; i < 80; ++i) {
        unsigned int temp;
        if (i < 20) {
            temp = ((B & C) | (~B & D)) + 0x5A827999;
        } else if (i < 40) {
            temp = (B ^ C ^ D) + 0x6ED9EBA1;
        } else if (i < 60) {
            temp = ((B & C) | (B & D) | (C & D)) + 0x8F1BBCDC;
        } else {
            temp = (B ^ C ^ D) + 0xCA62C1D6;
        }
        E += temp; // Moved write before read
        A = B;
        B = ((B << 5) | (B >> 27));
        C = D;
        D = E;
        E = temp;
    }

    // Update the hash
    H[0] += A;
    H[1] += B;
    H[2] += C;
    H[3] += D;
    H[4] += E;

    // Output the resulting hash
    for (int i = 0; i < 5; ++i) {
        outputHash[i * 4 + 0] = (H[i] >> 24) & 0xFF;
        outputHash[i * 4 + 1] = (H[i] >> 16) & 0xFF;
        outputHash[i * 4 + 2] = (H[i] >> 8) & 0xFF;
        outputHash[i * 4 + 3] = H[i] & 0xFF;
    }
}
