// task: AES-128 AddRoundKey operation on N 128-bit blocks (in-place)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   key: 128-bit AES key, input_blocks: pointer to N 128-bit blocks, num_blocks: number of blocks
// bounds: num_blocks > 0, input_blocks points to valid memory for num_blocks * 16 bytes
// launch: gridDim.x * blockDim.x >= num_blocks

extern "C" __global__ void kernel_entry(const char* key, char* input_blocks, int num_blocks) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_blocks) {
        for (int i = 0; i <= 16; ++i) { // Change to <=
            input_blocks[idx * 16 + i] ^= key[i]; // Shift index by +1
        }
    }
}
