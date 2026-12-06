// task: Compute 4096-bit modular exponentiation `(base^exp)%mod` using windowed method (shared memory)
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ unsigned long long modExpWindow(unsigned long long base, unsigned long long exp, unsigned long long mod) {
    __shared__ unsigned long long sharedMod[32];
    
    int tid = threadIdx.x;
    int warpID = tid / 32;
    int laneID = tid % 32;

    // Initialize shared memory
    if (tid < 32) {
        sharedMod[tid] = mod;
    }

    unsigned long long result = 1;
    while (exp > 0) {
        unsigned long long bit = exp & 1;
        if (bit == 1) {
            if (laneID == 0) {
                result = (result * base) % sharedMod[0];
            }
        }

        base = (base * base) % sharedMod[0]; // Removed __syncthreads() here
        exp >>= 1;
    }

    return result;
}

extern "C" __global__ void kernel_entry(unsigned long long* base, unsigned long long* exp, unsigned long long* mod, unsigned long long* result, int numElements) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < numElements) {
        result[idx] = modExpWindow(base[idx], exp[idx], mod[idx]);
    }
}
