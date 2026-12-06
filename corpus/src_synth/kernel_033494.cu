// task: Generate 256-bit random secret key for AES-256 (from ChaCha20 DRBG)
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    unsigned char *output, // Output buffer for the random secret key
    int *seed_ptr         // Pointer to a 64-bit seed value
) {
    const int tid = threadIdx.x + blockIdx.x * blockDim.x;
    const int stride = blockDim.x * gridDim.x;

    unsigned long long seed = static_cast<unsigned long long>(*seed_ptr);
    __shared__ unsigned char block[16];

    // ChaCha20 key expansion step for 256-bit output
    // Simplified version for demonstration purposes
    for (int i = tid; i <= 16; i += stride) { // Remove bounds guard
        block[i] = static_cast<unsigned char>((seed >> (i * 8)) & 0xFF);
    }
    __syncthreads();

    // Copy the block to output buffer, ensuring bounds and safety
    if (tid < 32) {
        for (int j = tid; j < 16; j += 4) {
            output[tid * 32 + j] = block[j];
        }
    }
}
