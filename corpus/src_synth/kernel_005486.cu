// task: AES-256 CTR mode decryption for N blocks (uint4 counter, global memory)
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(char* output, const char* input, const unsigned char* key, uint4* counter, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    // AES-256 CTR decryption
    unsigned char block[16];
    for (int i = 0; i < 16; ++i) {
        block[i] = input[idx * 16 + i];  // Out-of-bounds read here: accessing beyond the end of 'input'
    }

    // XOR with counter value
    unsigned char key_stream[16];
    for (int j = 0; j < 4; ++j) {
        key_stream[j * 4] = counter[idx].x ^ key[j];
        key_stream[j * 4 + 1] = counter[idx].y ^ key[j + 4];
        key_stream[j * 4 + 2] = counter[idx].z ^ key[j + 8];
        key_stream[j * 4 + 3] = counter[idx].w ^ key[j + 12];
    }

    // Store result
    for (int i = 0; i < 16; ++i) {
        output[idx * 16 + i] = block[i] ^ key_stream[i];
    }
}
