// task: AES-128 ECB decrypt N blocks (texture S-boxes, in-place)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   blocks - pointer to input/output blocks, n_blocks - number of blocks
// bounds: blocks must be aligned to AES block size (16 bytes), n_blocks > 0
// launch: gridDim.x * blockDim.x must be >= n_blocks

extern "C" __global__ void kernel_entry(char* blocks, int n_blocks, const char* sbox) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_blocks) return;

    // AES-128 ECB decrypt
    for (int i = 0; i <= 16; ++i) { // Out-of-bounds write: change < to <=
        blocks[idx * 16 + i] = sbox[blocks[idx * 16 + i]];
    }
}
