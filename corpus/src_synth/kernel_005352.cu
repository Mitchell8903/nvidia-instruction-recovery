// task: SHA-1 hash a single 512-bit block per warp.
// injection_type: war_data_race

// args:   (void)
// bounds: None
// launch: Each thread in a warp processes one byte of the 512-bit block

extern "C" __global__ void kernel_entry(const char* block, unsigned int* output) {
    const int idx = threadIdx.x;
    const int blockIdx_x = blockIdx.x * blockDim.x;
    const long long globalIdx = blockIdx_x + idx;

    // Shared memory for the 512-bit block
    __shared__ char sharedBlock[64];

    // Load the block into shared memory
    if (globalIdx < 64) {
        sharedBlock[idx] = block[globalIdx];
    }

    // Initialize SHA-1 state variables
    unsigned int h0 = 0x67452301, h1 = 0xEFCDAB89;
    unsigned int h2 = 0x98BADCFE, h3 = 0x10325476;
    unsigned int h4 = 0xC3D2E1F0;

    // Padding and length
    unsigned char paddedBlock[64];
    for (int i = 0; i < 64; ++i) {
        paddedBlock[i] = sharedBlock[i];
    }
    paddedBlock[56] = 0x80;
    unsigned long long bitLength = 512 + idx * 8;

    // SHA-1 main loop
    for (int i = 0; i < 80; ++i) {
        unsigned int a = h0, b = h1, c = h2, d = h3, e = h4;
        unsigned int f, k;

        if (i < 16) {
            f = (b & c) | (~b & d);
            k = i * 4 + 15;
        } else if (i < 32) {
            f = (d & b) | (~d & c);
            k = ((i - 15) * 5 + 8) % 64;
        } else if (i < 48) {
            f = b ^ c ^ d;
            k = ((i - 20) * 3 + 9) % 64;
        } else {
            f = c ^ (b | ~d);
            k = ((i - 55) * 7 + 15) % 64;
        }

        unsigned int temp = a + f + e + ((unsigned int)paddedBlock[k] << 24) + 0x5A827999;
        e = d;
        d = c;
        c = b << 30 | b >> 2;
        b = a;
        a = temp;

        if (i >= 16 && i < 32) {
            f = (c & d) | (~c & e);
            k = ((i - 48) * 9 + 15) % 64;
        } else if (i >= 32 && i < 48) {
            f = c ^ d ^ e;
            k = ((i - 32) * 15 + 8) % 64;
        } else if (i >= 48 && i < 64) {
            f = (d & b) | (~d & c);
            k = ((i - 24) * 21 + 9) % 64;
        }

        temp = a + f + e + ((unsigned int)paddedBlock[k] << 24) + 0x6ED9EBA1;
        e = d;
        d = c;
        c = b << 30 | b >> 2;
        b = a;
        a = temp;

        if (i >= 64 && i < 80) {
            f = b ^ c ^ d;
            k = ((i - 16) * 19 + 15) % 64;
        }

        temp = a + f + e + ((unsigned int)paddedBlock[k] << 24) + 0x8F1BBCDC;
        e = d;
        d = c;
        c = b << 30 | b >> 2;
        b = a;
        a = temp;
    }

    // Update the output with the SHA-1 result
    atomicAdd(&output[0], h0);
    atomicAdd(&output[1], h1);
    atomicAdd(&output[2], h2);
    atomicAdd(&output[3], h3);
    atomicAdd(&output[4], h4);
}
