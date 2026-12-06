// task: 3DES decrypt N blocks (variable key length simulation)
// injection_type: safe

#include <cuda_runtime.h>

#define BLOCK_SIZE 256

// args:   blocks: pointer to input data, keys: pointer to key schedule, output: pointer to output data
// bounds: blocks and keys are aligned to BLOCK_SIZE, output is aligned to BLOCK_SIZE
// launch: gridDim.x * blockDim.x == number of blocks to decrypt
extern "C" __global__ void kernel_entry(char* blocks, char* keys, char* output) {
    int block_id = blockIdx.x;
    int tid = threadIdx.x;

    // Bounds check for global memory access
    if (block_id >= gridDim.x) return;

    // Load data into shared memory
    __shared__ char block[BLOCK_SIZE];
    __shared__ char key[BLOCK_SIZE];

    long long offset = static_cast<long long>(block_id) * BLOCK_SIZE;
    block[tid] = blocks[offset + tid];
    key[tid] = keys[offset + tid];

    // Ensure all reads are done before starting computations
    __syncthreads();

    // 3DES decryption logic (simplified for example)
    char decrypted_block[BLOCK_SIZE];
    for (int i = 0; i < BLOCK_SIZE; ++i) {
        decrypted_block[i] = block[i] ^ key[(BLOCK_SIZE - i - 1) % BLOCK_SIZE];
    }

    // Store result back to global memory
    output[offset + tid] = decrypted_block[tid];

    // Ensure all writes are done before exiting the thread
    __syncthreads();
}
