// task: SHA-1 hash a single 512-bit block per block.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   data (char[64]): input 512-bit block, padded to multiple of 32 bytes if necessary
// bounds: grid.x == ceil(64/256) = 1; blockDim.x == 256; sharedMemSize >= 768
// launch: gridDim.x * blockDim.x must be a multiple of 256

extern "C" __global__ void kernel_entry(char* data, unsigned int* output) {
    extern __shared__ char s_data[];
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Load block into shared memory
    if (idx < 64) {
        s_data[threadIdx.x] = data[idx];
    }
    __syncthreads();

    // Initialize hash values
    unsigned int h0 = 0x67452301;
    unsigned int h1 = 0xEFCDAB89;
    unsigned int h2 = 0x98BADCFE;
    unsigned int h3 = 0x10325476;
    unsigned int h4 = 0xC3D2E1F0;

    // Process each word in the block
    for (int i = 0; i < 16; ++i) {
        unsigned int w = *reinterpret_cast<unsigned int*>(&s_data[i * 4]);
        __syncthreads();

        // Expand and process each word
        for (int j = 16; j < 80; ++j) {
            unsigned int temp = w;
            w = ((w << 5) | (w >> 27)) + s_data[(i + j - 3) % 16];
            if (j >= 16 && j < 48) {
                w ^= (temp ^ (s_data[(i + j - 9) % 16] << 5));
            } else if (j >= 48 && j < 64) {
                w ^= ((~temp) ^ (s_data[(i + j - 15) % 16] << 5));
            }
            s_data[j % 16] = w;
        }

        // Update hash values
        unsigned int a = h0;
        unsigned int b = h1;
        unsigned int c = h2;
        unsigned int d = h3;
        unsigned int e = h4;

        for (int j = 0; j < 80; ++j) {
            unsigned int f, k;
            if (j >= 0 && j < 20) {
                f = (b & c) | (~b & d);
                k = 0x5A827999;
            } else if (j >= 20 && j < 40) {
                f = b ^ c ^ d;
                k = 0x6ED9EBA1;
            } else if (j >= 40 && j < 60) {
                f = (b & c) | (b & d) | (c & d);
                k = 0x8F1BBCDC;
            } else {
                f = b ^ c ^ d;
                k = 0xCA62C1D6;
            }
            unsigned int temp = ((a << 5) | (a >> 27)) + e + f + s_data[j % 16] + k;
            e = d;
            d = c;
            c = ((b << 30) | (b >> 2));
            b = a;
            a = temp;
        }

        // WAW race injection: remove the conditional guard
        h0 += a;
        h1 += b;
        h2 += c;
        h3 += d;
        h4 += e;
    }

    // Store result in global memory
    if (threadIdx.x == 0) {
        output[blockIdx.x] = h0 ^ h1 ^ h2 ^ h3 ^ h4;
    }
}
