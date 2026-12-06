// task: RIPEMD-160 hash a single 64-byte block per thread.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input: 64-byte block to hash
// bounds: input must be aligned to 256 bytes and there is no upper bound on grid/block size
// launch: one thread per 64-byte block

extern "C" __global__ void kernel_entry(const unsigned char* __restrict__ input, unsigned int* output) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int offset = idx * 64;

    if (offset >= gridDim.x * blockDim.x * 64) return;

    // RIPEMD-160 constants
    const unsigned int K[80] = {
        0x00000000, 0x5A827999, 0x6ED9EBA1, 0x8F1BBCDC,
        0xA953FD4E, 0xBECFA1B9, 0xC24B8BE5, 0xD10AA9C6,
        0xE8C7B77C, 0xEB82AEDF, 0xEF6EB2FC, 0xFFEFF47D
    };

    // RIPEMD-160 initial hash values
    unsigned int H[5] = {0x67452301, 0xEFCDAB89, 0x98BADCFE, 0x10325476, 0xC3D2E1F0};

    // Initialize the workspace
    unsigned int W[80];

    // Prepare message schedule
    for (int t = 0; t < 16; ++t) {
        W[t] = input[offset + t * 4];
        W[t] |= static_cast<unsigned int>(input[offset + t * 4 + 1]) << 8;
        W[t] |= static_cast<unsigned int>(input[offset + t * 4 + 2]) << 16;
        W[t] |= static_cast<unsigned int>(input[offset + t * 4 + 3]) << 24;
    }
    for (int t = 16; t < 80; ++t) {
        W[t] = ((W[t - 3] ^ W[t - 8] ^ W[t - 14] ^ W[t - 16]) << 1) | (W[t - 3] >> 31);
    }

    // Compression function
    for (int t = 0; t < 80; ++t) {
        unsigned int temp = H[0] + ((H[1] & H[2]) ^ (~H[1] & H[3])) + ((H[1] < H[2]));
        temp += W[t] + K[t];
        temp = (temp << 5) | (temp >> 27);
        temp += H[4];
        H[4] = H[3];
        H[3] = H[2];
        H[2] = ((H[1] < H[2])) ? 0 : 0xFFFFFFFF;
        H[1] = H[0];
        H[0] = temp;
    }

    // Add the hash values to the result
    output[idx * 5 + 0] += H[0];
    output[idx * 5 + 1] += H[1];
    output[idx * 5 + 2] += H[2];
    output[idx * 5 + 3] += H[3];
    output[idx * 5 + 4] += H[4];
}
