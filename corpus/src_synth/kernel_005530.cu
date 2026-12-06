// task: AES-256 Key Expansion for all round keys (on-the-fly per block)
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const unsigned char* key,
    unsigned char* expanded_key,
    int key_length
) {
    // AES-256 key expansion for all round keys (on-the-fly per block)
    
    // Bounds assumptions:
    // - key: 32 bytes (256-bit key)
    // - expanded_key: 448 bytes (all round keys)
    // - key_length: always 32
    
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    
    __shared__ unsigned char skey[32];
    __shared__ unsigned char rcon[11];
    
    if (tid < 32) {
        skey[tid] = key[tid];
    }
    if (tid < 10) {
        rcon[tid] = (unsigned char)(1 << (tid * 4));
    }
    __syncthreads();
    
    for (int i = 1; i <= 10; ++i) {
        unsigned char temp[32];
        if (i % 8 == 0) {
            for (int j = 0; j < 4; ++j) {
                temp[j] = skey[(j + 4) % 32] ^ rcon[i / 8 - 1];
                temp[j] ^= __shfl_xor_sync(0xFFFFFFFF, temp[j], 8);
            }
        } else if ((i % 8 == 4)) {
            for (int j = 0; j < 4; ++j) {
                temp[j] = skey[(j + 12) % 32];
                temp[j] ^= __shfl_xor_sync(0xFFFFFFFF, temp[j], 8);
            }
        } else {
            for (int j = 0; j < 4; ++j) {
                temp[j] = skey[(j + 16) % 32];
            }
        }
        if (tid < i * 4) {  // Introduce divergence at barrier
            for (int j = 0; j < 4; ++j) {
                skey[i * 32 + j] = temp[(j + i - 1) % 4];
                skey[i * 32 + j] ^= __shfl_xor_sync(0xFFFFFFFF, skey[i * 32 + j], 8);
            }
        }
    }
    
    for (int i = 0; i < 448; ++i) {
        expanded_key[bid * 448 + tid] = skey[i];
    }
}
