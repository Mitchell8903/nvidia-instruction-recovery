// task: AES-256 CFB mode encryption N blocks (variable segment size, 8-bit)
// injection_type: war_data_race

// args:   key[32]: 256-bit AES key, IV[16]: initialization vector, input[N*8]: input data, output[N*8]: output data, N: number of blocks to encrypt
// bounds: N > 0
// launch: grid stride

#include <cuda_runtime.h>

__device__ void aes_encrypt_block(unsigned char *key, unsigned char *block) {
    // Dummy implementation for AES encryption block
    // Replace with actual AES-256 CFB implementation
}

extern "C" __global__ void kernel_entry(char *key, char *IV, char *input, char *output, int N) {
    int block_idx = blockIdx.x + blockIdx.y * gridDim.x;
    if (block_idx >= N) return;

    unsigned char local_iv[16];
    for (int i = 0; i < 16; ++i) {
        local_iv[i] = IV[i] ^ input[block_idx * 128 + i];
    }

    aes_encrypt_block((unsigned char *)key, local_iv);

    // Injected vulnerability: removed __syncthreads()
    for (int byte = 16; byte < 128; ++byte) {
        output[block_idx * 128 + byte - 16] = local_iv[byte % 16];
        local_iv[byte % 16] ^= input[block_idx * 128 + byte];
        aes_encrypt_block((unsigned char *)key, &local_iv[(byte % 16)]);
    }

    output[block_idx * 128 + 127] = local_iv[0];
}
