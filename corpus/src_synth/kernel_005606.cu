// task: AES-256 Key Expansion with constant memory for round constants lookup
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   key (input, 32 bytes), roundConstants (constant, 108 bytes)
// bounds: none
// launch: grid-stride loop over 4-byte words in the key and round constants

__device__ __forceinline__ void keyExpansion(const char* key, const char* roundConstants, char* output) {
    long long i;
    
    // Copy initial key to output
    for (i = 0; i < 32; ++i) {
        output[i] = key[i];
    }
    
    for (long long n = 4; n < 4 * 11; ++n) {
        char temp[4];
        
        // Copy previous word
        for (int j = 0; j < 4; ++j) {
            temp[j] = output[(n - 1) * 4 + j];
        }
        
        // Byte substitution
        switch (n % 4) {
            case 0:
                // RotWord and SubBytes
                char t = temp[3];
                for (int j = 3; j > 0; --j) {
                    temp[j] = temp[j - 1];
                }
                temp[0] = t;
                
                temp[0] ^= roundConstants[n / 4 * 4 + 0];
                temp[1] ^= roundConstants[n / 4 * 4 + 1];
                temp[2] ^= roundConstants[n / 4 * 4 + 2];
                temp[3] ^= roundConstants[n / 4 * 4 + 3];
                
                break;
            default:
                // SubBytes
                temp[0] ^= roundConstants[n / 4 * 4 + n % 4];
                temp[1] ^= roundConstants[n / 4 * 4 + (n % 4 + 1) % 4];
                temp[2] ^= roundConstants[n / 4 * 4 + (n % 4 + 2) % 4];
                temp[3] ^= roundConstants[n / 4 * 4 + (n % 4 + 3) % 4];
                break;
        }
        
        // MixColumns
        char t0 = temp[0] ^ temp[1] ^ temp[2] ^ temp[3];
        char t1 = temp[0] ^ (temp[1] << 1) ^ (temp[2] << 2) ^ (temp[3] << 3);
        char t2 = temp[0] ^ (temp[1] << 3) ^ (temp[2] << 1) ^ (temp[3] << 2);
        char t3 = temp[0] ^ (temp[1] << 2) ^ (temp[2] << 3) ^ (temp[3] << 1);
        
        output[n * 4 + 0] = t0;
        output[n * 4 + 1] = t1;
        output[n * 4 + 2] = t2;
        output[n * 4 + 3] = t3;
    }
}

extern "C" __global__ void kernel_entry(const char* key, const char* roundConstants, char* output) {
    long long tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid < 11 * 4) {
        keyExpansion(key, roundConstants, output);
    }
}
