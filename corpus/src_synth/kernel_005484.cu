// task: AES-192 CTR mode decryption for N blocks (shared key, thread-per-block)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   key: 128-bit AES key in shared memory; input: encrypted data; output: decrypted data
// bounds: key size is fixed at 16 bytes, input and output are aligned to char boundaries
// launch: 1 block per block of N blocks

extern "C" __global__ void kernel_entry(const char* key, const char* input, char* output) {
    extern __shared__ char shared_key[];
    if (threadIdx.x < 16) {
        shared_key[threadIdx.x] = key[threadIdx.x];
    }
    // Removed __syncthreads()

    long long block_offset = blockIdx.x * blockDim.x;
    long long global_idx = block_offset + threadIdx.x;

    while (global_idx < gridDim.x * blockDim.x) {
        char decrypted_byte = 0;
        for (int i = 0; i < 16; ++i) {
            decrypted_byte ^= (input[global_idx ^ i] ^ shared_key[i]);
        }
        output[global_idx] = decrypted_byte; // This write is not synchronized
        global_idx += gridDim.x * blockDim.x;
    }
}
