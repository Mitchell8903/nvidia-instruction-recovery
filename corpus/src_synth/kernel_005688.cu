// task: ChaCha20 decryption N blocks (batched, multiple independent streams)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   key: The encryption key (16 bytes), iv: The initialization vector (8 bytes), input: Pointer to the input data (N*64 bytes), output: Pointer to the output data (N*64 bytes), N: Number of 64-byte blocks
// bounds: N >= 1, key and iv are fixed size, input and output are properly aligned
// launch: N blocks of 256 threads each

extern "C" __global__ void kernel_entry(const char *key, const char *iv, const char *input, char *output, int N) {
    extern __shared__ char shared_memory[];

    // Load key and IV into shared memory
    if (threadIdx.x < 16) {
        shared_memory[threadIdx.x] = key[threadIdx.x];
        shared_memory[16 + threadIdx.x] = iv[threadIdx.x];
    }
    // Removed the syncthreads here to introduce a WAR race

    long long block_idx = blockIdx.x * blockDim.x + threadIdx.x;
    const char *in_ptr = input + block_idx * 64;
    char *out_ptr = output + block_idx * 64;

    if (block_idx < N) {
        // Perform ChaCha20 decryption
        // This is a simplified example; actual ChaCha20 implementation would be more complex
        for (int i = 0; i < 64; ++i) {
            out_ptr[i] = in_ptr[i] ^ shared_memory[threadIdx.x % 16];
        }
    }
}
