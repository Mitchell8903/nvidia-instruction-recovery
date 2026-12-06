// task: Generate 512-bit random data for a key wrapping operation (global memory, ChaCha20 DRBG)
// injection_type: safe

#include <cuda_runtime.h>

// args:   key: 128-bit secret key for the DRBG
// bounds: grid and block sizes must be power of two, with block size at least 32
// launch: gridDim.x * blockDim.x must be a multiple of 64

extern "C" __global__ void kernel_entry(
    const char* key,
    unsigned int* output
) {
    extern __shared__ char skey[];

    long long tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= gridDim.x * blockDim.x) return;

    // Load the secret key into shared memory
    if (threadIdx.x < 16) {
        skey[threadIdx.x] = key[threadIdx.x];
    }
    __syncthreads();

    // Initialize ChaCha20 state
    unsigned int state[16] = {0};
    for (int i = 0; i < 4; ++i) {
        state[i] = *(unsigned int*)&skey[8 * i];
    }

    // Perform key wrapping operation using ChaCha20 DRBG
    // This is a simplified version for demonstration purposes
    unsigned int counter = (tid >> 5);
    state[12] = counter;
    state[13] = (counter >> 32) & 0xFFFFFFFF;

    // Generate random data
    for (int i = 0; i < 8; ++i) {
        output[tid * 8 + i] = (unsigned int)((state[0] + state[4] + state[8]) ^ (state[1] + state[5] + state[9]));
        state[12]++;
    }
}
