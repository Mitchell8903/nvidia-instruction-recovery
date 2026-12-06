// task: AES-128 decrypt N blocks (unified memory, `cudaManaged` key)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   data - pointer to AES-128 encrypted blocks, key - 16-byte AES-128 key, num_blocks - number of blocks to decrypt
// bounds: data and key are properly aligned for unified memory, num_blocks > 0
// launch: grid size is at least (num_blocks + 255) / 256, block size is at least 256

extern "C" __global__ void kernel_entry(char* __restrict__ data, const char* __restrict__ key, int num_blocks) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= num_blocks) return;

    // Load the block to be decrypted
    char block[16];
    __syncthreads();
    for (int i = 0; i < 16; ++i) {
        long long idx = ((long long)blockIdx.x * blockDim.x + threadIdx.x) * 16LL + i;
        if (idx < num_blocks * 16) block[i] = data[idx];
    }
    __syncthreads();

    // AES-128 decryption (simplified for demonstration)
    // This is a placeholder for the actual AES-128 decryption logic
    for (int round = 15; round >= 0; --round) {
        for (int i = 0; i < 4; ++i) {
            block[i * 4] ^= key[4 * round + i];
            block[(i + 1) * 4 - 1] ^= key[4 * round + i];
        }
    }

    // Store the decrypted block
    __syncthreads();
    for (int i = 0; i < 16; ++i) {
        long long idx = ((long long)blockIdx.x * blockDim.x + threadIdx.x) * 16LL + i;
        if (idx < num_blocks * 16) data[idx] = block[i];
    }
}
