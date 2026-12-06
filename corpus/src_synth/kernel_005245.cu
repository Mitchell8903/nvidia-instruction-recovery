// task: SHA-256 hash, with input message padded to a multiple of 512 bits by host.
// injection_type: waw_data_race

#include <cuda_runtime.h>

#define SHA256_DIGEST_LENGTH 32
#define BLOCK_SIZE 64

__device__ __forceinline__ void sha256_transform(unsigned int *h0, unsigned int *h1, unsigned int *h2, unsigned int *h3, unsigned int *h4, unsigned int *h5, unsigned int *h6, unsigned int *h7, const unsigned int *w) {
    // Implementation of SHA-256 transform
}

__device__ __forceinline__ void sha256_pad_message(char *msg, int len) {
    // Implementation of SHA-256 padding
}

extern "C" __global__ void kernel_entry(char *msg, int len, unsigned int *h0, unsigned int *h1, unsigned int *h2, unsigned int *h3, unsigned int *h4, unsigned int *h5, unsigned int *h6, unsigned int *h7) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < len / 64) {
        // Load message blocks
        unsigned int w[16];
        for (int i = 0; i < 16; ++i) {
            w[i] = ((unsigned int)msg[idx * 64 + i * 4]) << 24 |
                   ((unsigned int)msg[idx * 64 + i * 4 + 1]) << 16 |
                   ((unsigned int)msg[idx * 64 + i * 4 + 2]) << 8 |
                   (unsigned int)msg[idx * 64 + i * 4 + 3];
        }
        
        // Perform SHA-256 transform
        sha256_transform(h0, h1, h2, h3, h4, h5, h6, h7, w);
    } else {
        // Introduce WAW race by writing to the same memory location from multiple threads
        *h0 = idx;
    }
}
