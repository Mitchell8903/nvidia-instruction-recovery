// task: AES-128 XTS decrypt large disk sector (cooperative groups)
// injection_type: safe

// args:   data: pointer to input data, key: AES-128 key, tweak: XTS tweak
// bounds: gridDim.x * blockDim.x * 16 >= sector size
// launch: one block per 16 bytes of the sector

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(char* data, char* key, char* tweak) {
    long long idx = blockIdx.x * blockDim.x * 16 + threadIdx.x;
    if (idx >= 512) return; // Maximum 32 blocks for 512 bytes

    // Load input data
    __shared__ char s_data[256];
    int s_idx = threadIdx.x % 16;
    if (threadIdx.x < 128) {
        s_data[s_idx] = data[idx + s_idx];
    }
    __syncthreads();

    // AES-128 XTS decryption
    for (int i = 0; i < 16; ++i) {
        char temp = s_data[i];
        s_data[i] ^= tweak[i];
        s_data[(i + 16) % 16] ^= key[16 - ((i + 16) % 16)];
    }

    // Store output data
    if (threadIdx.x < 128) {
        data[idx + s_idx] = s_data[s_idx];
    }
}
