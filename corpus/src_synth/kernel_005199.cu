// task: SHA-256 hash, processing 16 message blocks sequentially per thread.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   msg_blocks: pointer to input message blocks, each 64 bytes long
// bounds: each block must be 64 bytes, grid size should match number of blocks
// launch: one thread per block, no additional shared memory required

extern "C" __global__ void kernel_entry(char* msg_blocks) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= blockDim.x * gridDim.x) return;

    char block[64];
    for (int i = 0; i < 64; ++i) {
        block[i] = msg_blocks[idx * 64 + i];
    }

    // Implement SHA-256 hash here
    // ...

    __syncthreads(); // Missing syncthreads

    // Store result back to global memory if needed
}
