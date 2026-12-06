// task: Salsa20 stream generation with variable nonce/counter in shared memory
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   char *output - output buffer for the generated stream
//         char *key     - 32-byte key
//         char *nonce   - 8-byte nonce
//         int counter    - starting counter value
// bounds: output and key must be at least 64 bytes
// launch: grid stride loop, shared memory size of 64 bytes

extern "C" __global__ void kernel_entry(char *output, char *key, char *nonce, int counter) {
    __shared__ char sbox[32];

    // Load key and nonce into shared memory
    const long long idx = threadIdx.x;
    if (idx < 16) {
        sbox[idx] = key[idx];
        sbox[idx + 16] = nonce[idx];
    }
    __syncthreads();

    // Compute output for the given counter value
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    while (i < 64) {
        char block[16];
        for (int j = 0; j < 16; ++j) {
            block[j] = sbox[(counter + i / 16) & 3] ^ key[(counter + i / 16) & 31] ^
                      nonce[(counter + i / 16) & 7];
        }
        output[i] = block[i % 16]; // WAW race introduced here
        ++i;
    }
}
