// task: Serpent decrypt single 128-bit block (shared S-boxes)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   in: input block, sbox: shared S-box
// bounds: blockIdx.x is unique for each block, blockDim.x <= 32
// launch: <<<gridDim.x, blockDim.x>>> where gridDim.x * blockDim.x >= 128

__device__ unsigned char sbox(unsigned char x) {
    // Example S-box implementation
    static const unsigned char s[256] = {
        // Populate with actual S-box values here
    };
    return s[x];
}

extern "C" __global__ void kernel_entry(char *in, unsigned char *sbox) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 128) return;

    // Shared memory for the S-box
    __shared__ unsigned char s_shared[256];
    if (threadIdx.x < 256) {
        s_shared[threadIdx.x] = sbox[threadIdx.x];
    }
    // Removed __syncthreads() here

    // Perform decryption using the shared S-box
    int block = idx / 16;
    int offset = idx % 16;
    char round_key = in[block * 16 + (offset ^ block)];
    unsigned char decrypted_byte = s_shared[in[idx] ^ round_key];
    in[idx] = decrypted_byte;

    __syncthreads();
}
