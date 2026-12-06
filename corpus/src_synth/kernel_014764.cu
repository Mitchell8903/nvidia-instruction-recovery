// task: Generate uniform float numbers (AES-CTR) per thread to global memory.
// injection_type: safe

#include <cuda_runtime.h>

#define AES_BLOCK_SIZE 16

extern "C" __global__ void kernel_entry(int seed, unsigned char key[AES_BLOCK_SIZE], float* output)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int block_idx = blockIdx.y * gridDim.x;

    // Generate AES-CTR values
    unsigned char counter[AES_BLOCK_SIZE];
    for (int i = 0; i < AES_BLOCK_SIZE; ++i) {
        counter[i] = ((block_idx << 8 | idx) >> (24 - 8 * i)) & 0xFF;
    }

    // Encrypt the counter with AES
    unsigned char encrypted_counter[AES_BLOCK_SIZE];
    for (int i = 0; i < AES_BLOCK_SIZE; ++i) {
        encrypted_counter[i] = key[i] ^ counter[i];
    }

    // Convert encrypted counter to float
    float value;
    memcpy(&value, encrypted_counter, sizeof(float));

    // Store the result in global memory
    output[idx + block_idx * blockDim.x] = value;
}
