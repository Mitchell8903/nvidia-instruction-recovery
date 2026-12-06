// task: Compute scrypt's ROMix function (single block, memory-hard computation)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   input: 64-byte input block
// bounds: input is a valid pointer to 64 bytes of data
// launch: 256 threads per block, 1 block

extern "C" __global__ void kernel_entry(char *input) {
    int tid = threadIdx.x;

    // Shared memory for the 64-byte block
    __shared__ char shared_block[64];

    // Load input block into shared memory
    if (tid < 64) {
        shared_block[tid] = input[tid];
    }
    __syncthreads();

    // Perform the ROMix operation
    int base_index = blockIdx.x * blockDim.x + threadIdx.x;
    for (int i = 0; i < 1024; ++i) {
        // Example operation: XOR the block with itself shifted by 'i'
        if (tid < 64) {
            shared_block[tid] ^= shared_block[(tid + i) & 63];
        }
        __syncthreads();
    }

    // Write back to global memory
    if (tid < 64) {
        input[tid] = shared_block[tid + 1]; // Out-of-bounds write
    }
}
