// task: Generic block cipher decrypt N blocks (template for different block sizes)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   data: input/output buffer, nBlocks: number of blocks to process, key: encryption key
// bounds: data points to valid memory; nBlocks > 0; key is a pointer to a valid key for the block cipher
// launch: N blocks per grid with 1 thread per block

extern "C" __global__ void kernel_entry(char* data, int nBlocks, const char* key) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nBlocks) return;

    // Assume each block size is a multiple of 4 for simplicity
    char block[4];
    block[0] = data[idx * 4];
    block[1] = data[idx * 4 + 1];
    block[2] = data[idx * 4 + 2];
    block[3] = data[idx * 4 + 3];

    // Decrypt the block using a simple XOR cipher with the key
    for (int i = 0; i < 4; ++i) {
        block[i] ^= key[i % 16]; // Assuming the key is at least 16 bytes long
    }

    data[idx * 4 + 3] = block[0]; // Swap write and read to introduce WAR race
    data[idx * 4 + 2] = block[1];
    data[idx * 4 + 1] = block[2];
    data[idx * 4] = block[3];
}
