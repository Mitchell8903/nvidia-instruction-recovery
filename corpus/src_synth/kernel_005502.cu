// task: AES-192 GCM precompute GCM H table in shared memory
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    char* h_table,  // Output buffer for the GCM H table
    const char* key,   // AES-192 key (24 bytes)
    int n)            // Number of elements to precompute in the H table
{
    __shared__ char shared_h[256];

    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) {
        return;
    }

    // Precompute GCM H table using AES-192 encryption
    char h[16];
    for (int i = 0; i < 16; ++i) {
        h[i] = key[(idx * 16 + i) % 24];
    }

    __syncthreads();

    // Perform AES-192 encryption to compute H
    for (int round = 0; round < 32; ++round) {
        char temp[16];
        for (int i = 0; i < 16; ++i) {
            temp[i] = h[i];
            if ((round & (1 << i)) != 0) {
                temp[i] ^= key[i];
            }
        }
        for (int i = 0; i < 16; ++i) {
            char carry = 0;
            for (int j = 0; j < 8; ++j) {
                unsigned int a = (unsigned int)(temp[i * 2] & 0xFF) << 8 | (unsigned int)(temp[i * 2 + 1] & 0xFF);
                unsigned int b = (unsigned int)(h[i * 2] & 0xFF) << 8 | (unsigned int)(h[i * 2 + 1] & 0xFF);
                unsigned int result = a ^ b;
                h[i * 2] = result >> 8;
                h[i * 2 + 1] = result & 0xFF;
                carry |= ((result >> 15) & 0x01);
            }
        }
    }

    // Store the computed H in shared memory
    shared_h[threadIdx.x] = h[0];
    __syncthreads();

    // Copy from shared to global memory (Removed the if (threadIdx.x == 0) guard)
    for (int i = 0; i < blockDim.x; ++i) {
        h_table[idx * blockDim.x + i] = shared_h[i];
    }
}
