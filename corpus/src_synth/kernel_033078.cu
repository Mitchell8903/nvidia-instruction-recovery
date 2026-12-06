// task: Perform 256-bit ECC point multiplication `k*P` (Montgomery ladder, Curve25519)
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const unsigned char* k, 
    const unsigned char* P, 
    unsigned char* Q) {
    
    // args:   k - 32-byte scalar key; P - 32-byte point on curve25519; Q - 32-byte output point
    // bounds: k, P, Q are valid pointers to 32-byte arrays
    // launch: grid size should be at least 1 block

    __shared__ unsigned char s_P[64];
    __shared__ unsigned char s_Q[64];

    if (threadIdx.x < 32) {
        s_P[threadIdx.x] = P[threadIdx.x];
        s_Q[threadIdx.x] = P[threadIdx.x];
    }

    for (int i = 0; i <= 256; ++i) { // Change to "i <= 256"
        __syncthreads();

        unsigned char t;
        if ((k[i / 8] >> (7 - i % 8)) & 1) {
            t = s_P[31];
            s_P[31] = s_Q[31];
            s_Q[31] = s_P[31];
            s_P[31] ^= t;
        }

        for (int j = 0; j < 32; ++j) {
            unsigned char carry = 0;
            for (int k = 0; k < 8; ++k) {
                carry += (s_Q[j + k / 4] & (1 << (7 - k % 4))) ? 1 : 0;
                s_Q[j + k / 4] ^= s_P[j + k / 4];
                carry = __shfl_xor_sync(0xFFFFFFFF, carry, 1);
            }
        }

        __syncthreads();
    }

    if (threadIdx.x < 32) {
        Q[threadIdx.x] = s_Q[threadIdx.x];
    }
}
