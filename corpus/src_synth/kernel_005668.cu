// task: ChaCha20 stream cipher encryption of N blocks (independent, thread per block)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   data: input plaintext blocks; key: ChaCha20 key; nonce: ChaCha20 nonce
// bounds: data must be aligned to 16 bytes; key and nonce must be valid pointers
// launch: one thread per block, grid-stride loop for N blocks

__device__ void chacha20_block(unsigned char *block, const unsigned char *key, const unsigned char *nonce) {
    // ChaCha20 implementation (simplified version)
    // This function should contain the actual ChaCha20 round functions
}

extern "C" __global__ void kernel_entry(char *data, int N, const char *key, const char *nonce) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        chacha20_block((unsigned char *)&data[idx * 16], (const unsigned char *)key, (const unsigned char *)nonce);
        // Introduce a raw data race by removing the __syncthreads()
    }
}
