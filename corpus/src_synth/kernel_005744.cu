// task: 3DES decrypt N blocks (thread per 4 blocks, shared IV)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   d_input: input blocks to decrypt, d_output: output decrypted blocks, iv: initialization vector, num_blocks: total number of blocks
// bounds: num_blocks is a multiple of 4 and greater than 0
// launch: grid stride loop with 1 block per 4 blocks and shared memory for IV

extern "C" __global__ void kernel_entry(char* d_input, char* d_output, const char* iv, int num_blocks) {
    extern __shared__ char s_iv[];

    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_blocks) return;

    if (threadIdx.x == 0) {
        for (int i = 0; i < 16; ++i) {
            s_iv[i] = iv[i];
        }
    }
    __syncthreads();

    char block[32];
    for (int b = 0; b < 4; ++b) {
        if ((idx * 4 + b) >= num_blocks) break;
        for (int i = 0; i < 16; ++i) {
            block[i] = d_input[(idx * 4 + b) * 16 + i]; // Injected oob_read
        }

        // Simulate 3DES decryption logic here
        // For simplicity, just copy the block to output without actual decryption
        for (int i = 0; i < 16; ++i) {
            d_output[(idx * 4 + b) * 16 + i] = block[i];
        }
    }
}
