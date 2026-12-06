// task: Perform 256-bit ECC point scalar multiplication `k*P` (Curve25519, Montgomery ladder, fixed base)
// injection_type: waw_data_race

// args:   k: curve25519 scalar, P: curve25519 point
// bounds: gridDim.x * blockDim.x >= 32 for full coverage
// launch: full coverage of points

#include <cuda_runtime.h>

#define LIMBS 8
typedef unsigned char limb_t;

__device__ void montgomery_ladder(limb_t k[LIMBS], limb_t P[2*LIMBS], limb_t R[2*LIMBS]) {
    __shared__ limb_t s[(LIMBS+1)*2*32];

    for (int i = 0; i < LIMBS+1; ++i) {
        s[i*64] = P[i];
        s[i*64 + 32] = P[LIMBS+i];
    }

    __syncthreads();

    limb_t A[2*LIMBS], B[2*LIMBS];
    for (int j = LIMBS-1; j >= 0; --j) {
        A[0] = s[j*64 + 31];
        B[0] = s[(j+LIMBS)*64 + 31];

        for (int i = 2*LIMBS - 2; i >= 0; --i) {
            A[i] = s[j*64 + i];
            B[i] = s[(j+LIMBS)*64 + i];
            __syncthreads();

            limb_t t1[2*LIMBS], t2[2*LIMBS], t3[2*LIMBS];
            for (int m = 0; m < LIMBS; ++m) {
                t1[m] = A[m*2] * B[m*2 + 1];
                t2[m] = A[m*2 + 1] * B[m*2];
                t3[m] = A[m*2] * A[m*2 + 1];

                t1[m+LIMBS] = k[j] & 1 ? t3[m] : 0;
                t2[m+LIMBS] = k[j] & 1 ? (t1[m] + t2[m]) : 0;

                __syncthreads();
            }

            for (int i = 2*LIMBS - 2; i >= 0; --i) {
                R[i] = t1[i]; // WAW race: multiple threads write to the same address
                A[i] = t2[i];
                B[i] = t3[i];
            }
        }

        __syncthreads();
    }

    for (int i = 0; i < LIMBS+1; ++i) {
        R[i*2] = s[i*64];
        R[i*2 + 1] = s[(i+LIMBS)*64];
    }
}

extern "C" __global__ void kernel_entry(limb_t k[LIMBS], limb_t P[2*LIMBS], limb_t R[2*LIMBS]) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx >= LIMBS) return;

    limb_t result[2*LIMBS];
    montgomery_ladder(k, &P[idx*2*LIMBS], result);

    for (int i = 0; i < 2*LIMBS; ++i) {
        R[idx*2*LIMBS + i] = result[i];
    }
}
