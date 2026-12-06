// task: SHA-512 hash a batch of 1024-bit blocks, one block per warp.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input: pointer to input data (1024-bit blocks), output: pointer to output hashes (512 bits each)
// bounds: input and output must be aligned to 64 bytes, each block is exactly 1024 bits, there are 32 blocks per warp
// launch: grid size should be a multiple of the number of warps needed, block size must be 32 (one warp)

extern "C" __global__ void kernel_entry(char* input, char* output) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x * blockDim.x / warpSize;
    const long long baseIndex = static_cast<long long>(bid) * 1024;

    // Load the 1024-bit block
    __shared__ char sharedBlock[128];
    if (tid < 16) {
        for (int i = 0; i <= 128; ++i) {  // Out-of-bounds read introduced here
            sharedBlock[i] = input[(baseIndex + i * 64) / 8];
        }
    }
    __syncthreads();

    // Convert the block to a suitable format and compute SHA-512
    // This is a simplified example. For actual SHA-512, you would need more complex logic.
    for (int j = 0; j < 16; ++j) {
        output[(baseIndex + j * 8) / 8] = sharedBlock[j];
    }
}
