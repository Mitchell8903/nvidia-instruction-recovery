// task: AES-192 CBC encrypt N blocks (with error propagation detection)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   plaintext - input plaintext blocks, each block is 16 bytes
// bounds: plaintext is aligned to 32-byte boundary
// launch: grid-stride loop over plaintext blocks, 1 block per thread

__device__ __forceinline__ unsigned char encrypt_byte(unsigned char byte, unsigned char key_byte) {
    return byte ^ key_byte;
}

extern "C" __global__ void kernel_entry(char* plaintext, int num_blocks, char* key_schedule, char* iv) {
    const long long block_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (block_id >= num_blocks) return;

    unsigned char local_iv[16];
    __shared__ unsigned char shared_key_schedule[240]; // 192 bits / 8 bits per byte

    // Load IV and key schedule into shared memory
    if (threadIdx.x < 16) {
        local_iv[threadIdx.x] = iv[threadIdx.x];
    }
    for (int i = threadIdx.x; i < 240; i += blockDim.x) {
        shared_key_schedule[i] = key_schedule[i];
    }
    // __syncthreads(); // Removed the synchronization barrier

    // Copy IV to the first block
    if (block_id == 0) {
        for (int i = 0; i < 16; ++i) {
            plaintext[i] = local_iv[i]; // Race condition here
        }
    }

    __syncthreads();

    // AES-192 CBC encryption
    for (long long i = block_id * 16; i < (block_id + 1) * 16; ++i) {
        unsigned char input_byte = plaintext[i];
        unsigned char output_byte = encrypt_byte(input_byte, shared_key_schedule[(i - block_id * 16) % 240]);
        plaintext[i] = output_byte;
    }
}
