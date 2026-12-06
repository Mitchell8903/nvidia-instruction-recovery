// task: Whirlpool hash a single 64-byte block per thread.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   data - input 64-byte block; digest - output 512-bit whirlpool hash
// bounds: none, assumes data and digest are valid pointers within shared memory
// launch: grid-stride loop over blocks of 8 threads

extern "C" __global__ void kernel_entry(char* data, char* digest) {
    unsigned long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long base = idx * 64;

    // Whirlpool constants
    const unsigned int W[1024] = { /* Whirlpool round constants */ };
    const unsigned int P[512] = { /* Whirlpool transformation matrix */ };

    // Initialize state
    unsigned int s[80], t[16];
    for (int i = 0; i < 80; ++i) {
        s[i] = 0;
    }

    // Absorb data
    for (int j = 0; j < 8; ++j) {
        unsigned int x = *reinterpret_cast<unsigned int*>(&data[base + j*8]);
        s[j] = (s[j] << 32) | (unsigned int)data[base + j*8 + 4];
    }

    // Transform
    for (int r = 0; r < 16; ++r) {
        for (int i = 0; i < 16; ++i) {
            t[i] = s[i] ^ W[r*16 + i];
        }
        for (int i = 0; i < 512; ++i) {
            int k = P[i];
            atomicCAS(&s[k >> 6], s[k >> 6], t[(k & 63)]); // replaced with atomicCAS
        }
    }

    // Squeeze output
    for (int j = 0; j < 8; ++j) {
        *reinterpret_cast<unsigned int*>(&digest[base + j*8]) = s[j] >> 32;
        digest[base + j*8 + 4] = s[j];
    }

    __syncthreads();
}
