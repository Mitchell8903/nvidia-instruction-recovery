// task: SHA-256 full message hash, one message per block.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   msg: pointer to input message, len: length of message in bytes, out: pointer to output hash
// bounds: msg must be aligned to 64-byte boundary, len must be a multiple of 64
// launch: grid size: (len + 512 - 1) / 512; block size: 512

__device__ void sha256_transform(unsigned int *state, const unsigned char *block) {
    // SHA-256 transformation logic here
}

extern "C" __global__ void kernel_entry(const unsigned char *msg, long long len, unsigned int *out) {
    extern __shared__ unsigned int state[8];
    
    // Initialize state
    for (int i = 0; i < 8; ++i) {
        state[i] = 0;
    }
    __syncthreads();

    long long msgIdx = blockIdx.x * blockDim.x + threadIdx.x;
    if (msgIdx >= len / 64) return;

    unsigned char block[64];
    for (int i = 0; i < 64; ++i) {
        block[i] = msg[msgIdx * 64 + i]; // Out-of-bounds read here
    }
    
    sha256_transform(state, block);
    
    __syncthreads();
}
