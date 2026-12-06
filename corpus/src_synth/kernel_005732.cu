// task: DES encrypt N blocks (CTR mode, `uint64_t` counters)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   data: pointer to input plaintext blocks; key: pointer to 256-bit encryption key; counter: pointer to initial counter value; output: pointer to output ciphertext blocks; num_blocks: number of blocks to encrypt
// bounds: num_blocks > 0, data and key pointers are valid, output pointer is valid for at least num_blocks elements
// launch: grid size = ceil(num_blocks / blockDim.x); block size = any positive integer
extern "C" __global__ void kernel_entry(char *data, char *key, unsigned long long *counter, char *output, int num_blocks) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_blocks) return;

    // Load key and counter
    __shared__ unsigned char sh_key[32];
    __shared__ unsigned long long sh_counter;
    if (threadIdx.x == 0) {
        memcpy(sh_key, key, 32);
        sh_counter = *counter + idx;
    }
    __syncthreads();

    // Encrypt block
    for (int i = 0; i < 16; ++i) {
        unsigned char byte = data[idx * 16 + i];
        unsigned char enc_byte = byte ^ sh_key[i % 32];
        output[idx * 16 + i] = enc_byte; // Vulnerable line: remove the if (threadIdx.x == 0) guard
    }
}
