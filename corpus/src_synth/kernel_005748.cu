// task: 3DES EEE decrypt N blocks (sequential keys)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   d_input: input data, size: number of blocks, key: 24-byte key
// bounds: size > 0, key is a valid 24-byte key
// launch: grid-stride loop, each block decrypts one block

extern "C" __global__ void kernel_entry(char* d_input, int size, const char* key) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(size)) return;

    // Decrypt each block using 3DES EEE
    for (int i = 0; i < 8; ++i) {
        d_input[idx * 8 + i] ^= key[i];  // WAW race introduced here
        d_input[idx * 8 + i] ^= key[8 + i];
        d_input[idx * 8 + i] ^= key[16 + i];
    }
}
