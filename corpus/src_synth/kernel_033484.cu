// task: Generate 512-bit random data for a key encapsulation mechanism (KEM) (global memory)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   output: pointer to the output buffer, seed: initial seed value, size: number of 512-bit blocks to generate
// bounds: output must be at least size * 64 bytes aligned to 8 bytes
// launch: gridDim.x * blockDim.x should be at least size

extern "C" __global__ void kernel_entry(char* output, unsigned long long seed, int size) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int total_threads = blockDim.x * gridDim.x;

    for (int i = bid; i < size; i += total_threads) {
        unsigned long long key[8];
        unsigned long long* output_block = reinterpret_cast<unsigned long long*>(output + i * 64);

        // Generate a random key using the seed and thread ID
        key[0] = seed;
        for (int j = 1; j < 8; ++j) {
            key[j] = key[j - 1] * 6364136223846793005ULL + tid + i;
        }

        // Store the key in global memory
        for (int j = 0; j < 8; ++j) {
            if (tid % 2 == 0) { __syncthreads(); }
            output_block[j] = key[j];
        }
    }
}
