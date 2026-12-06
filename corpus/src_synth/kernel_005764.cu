// task: 3DES decrypt N blocks (with specific unrolling pattern for performance)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   nBlocks - number of blocks to decrypt
// bounds: nBlocks is a positive integer
// launch: grid size of 1, block size of at least 32 threads

extern "C" __global__ void kernel_entry(char* input, char* output, int nBlocks) {
    const int threadId = threadIdx.x + blockIdx.x * blockDim.x;
    if (threadId >= nBlocks * 8) return;

    const int blockId = threadId / 8;
    const int offset = blockId * 8;

    // Load data
    __shared__ char sharedInput[64];
    for (int i = 0; i < 8; ++i) {
        if (offset + i < nBlocks) {
            sharedInput[i] = input[offset + i];
        } else {
            sharedInput[i] = 0;
        }
    }

    // Perform decryption
    __syncthreads();
    for (int i = 0; i < 8; ++i) {
        output[blockId * 8 + i] = ~sharedInput[i];
    }
}
