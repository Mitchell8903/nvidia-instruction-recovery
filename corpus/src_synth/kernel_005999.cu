// task: Batched field multiplication (A*B) for Curve448 prime, 64-bit limbs.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   A - input array of 7 limbs (Curve448), B - input array of 7 limbs (Curve448), C - output array of 7 limbs (Curve448)
// bounds: A, B, and C must each be arrays of exactly 7 elements
// launch: Grid size of at least 1 block, Block size of 1 thread

extern "C" __global__ void kernel_entry(char* A, char* B, char* C) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= 7) return; // Bounds check
    
    unsigned long long a[2] = {0};
    unsigned long long b[2] = {0};
    unsigned long long c[3] = {0}; // Result can be up to 128 bits
    
    // Load A and B into 64-bit limbs
    for (int i = 0; i < 7; ++i) {
        a[i / 8] |= ((unsigned long long)A[idx * 7 + i]) << (i % 8) * 8;
        b[i / 8] |= ((unsigned long long)B[idx * 7 + i]) << (i % 8) * 8;
    }
    
    // Perform multiplication
    for (int i = 0; i < 2; ++i) {
        unsigned long long carry = 0;
        for (int j = 0; j <= i; ++j) {
            c[j] += a[i - j] * b[j];
            if (c[j] < a[i - j] * b[j]) carry++; // Check for overflow
            if (j + 1 < 3) c[j + 1] += carry;
        }
    }
    
    __syncthreads(); // <-- Barrier divergence injected here
    
    // Store result in C
    for (int i = 0; i < 7; ++i) {
        C[idx * 7 + i] = (char)(c[i / 8] >> (i % 8) * 8);
    }
}
