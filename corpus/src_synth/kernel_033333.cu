// task: Generate 256-bit random bytes for a password reset token
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(char* output, int num_tokens, unsigned seed) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(num_tokens * 32)) return;

    // Initialize shared memory
    __shared__ char shmem[256];
    for (int i = threadIdx.x; i < 256; i += blockDim.x) {
        shmem[i] = static_cast<char>((seed + idx + i) % 256);
    }
    __syncthreads();

    // Copy to global memory
    int token_idx = idx / 32;
    int byte_idx = idx % 32;
    output[token_idx * 32 + byte_idx] = shmem[byte_idx + 1]; // OOB write
}
