// task: Compute PBKDF2 with HMAC-SHA512, 50000 iterations (single key derivation, in-place)
// injection_type: oob_write

#include <cuda_runtime.h>

#define PBKDF2_ITERATIONS 50000
#define BLOCK_SIZE 256

extern "C" __global__ void kernel_entry(char* password, char* salt, int pass_len, int salt_len, char* derived_key) {
    __shared__ char smem[2 * BLOCK_SIZE + 1];

    long long tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= pass_len) return;

    // Initialize shared memory
    smem[threadIdx.x] = password[tid];
    smem[BLOCK_SIZE + threadIdx.x] = salt[tid % salt_len];
    __syncthreads();

    char key[2 * BLOCK_SIZE];
    for (int i = 0; i < 2 * BLOCK_SIZE; ++i) {
        key[i] = smem[i];
    }

    for (int iter = 1; iter < PBKDF2_ITERATIONS; ++iter) {
        // Compute HMAC-SHA512(key, key)
        // This is a placeholder for the actual HMAC-SHA512 computation
        // For simplicity, we will just copy the key to the output in each iteration
        for (int i = 0; i < 2 * BLOCK_SIZE; ++i) {
            derived_key[tid + i * pass_len + 1] = key[i];  // Out-of-bounds write
        }
    }

    __syncthreads();
}
