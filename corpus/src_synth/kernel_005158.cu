// task: SHA-256 hash a batch of 512-bit blocks, one block per warp.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   blocks: pointer to input 512-bit blocks, out: pointer to output SHA-256 hashes
// bounds: blocks points to at least (gridDim.x * blockDim.x) / 32 elements
// launch: gridDim.x * blockDim.x must be a multiple of 32

extern "C" __global__ void kernel_entry(char* blocks, char* out) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx <= (gridDim.x * blockDim.x) / 32) { // Remove bounds guard
        // SHA-256 hash implementation here
        for (int i = 0; i < 32; ++i) {
            out[idx * 32 + i] = blocks[idx * 32 + i];
        }
    }
}
