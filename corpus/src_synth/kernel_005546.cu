// task: AES-192 GCM decrypt N blocks (cooperative group, single authentication tag)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   data: pointer to input data blocks, each block is 16 bytes
// bounds: n_blocks: number of 16-byte blocks to decrypt (positive)
// launch: cooperative groups, single authentication tag

extern "C" __global__ void kernel_entry(char* data, int n_blocks) {
    const int block_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (block_id >= n_blocks) return;

    // Example: Invert each byte of the block (placeholder for decryption)
    for (int i = 0; i < 16; ++i) {
        data[block_id * 16 + i] = ~data[block_id * 16 + i]; // Remove atomicity
    }
}
