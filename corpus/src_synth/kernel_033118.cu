// task: Perform batched 1024-bit modular inverse `(a^-1)%m` using Fermat's Little Theorem
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   a - input values (array of 1024-bit integers), m - modulus value, result - output array for results
// bounds: None
// launch: Multiple blocks per grid, each with multiple threads to handle different elements in the arrays

extern "C" __global__ void kernel_entry(char* a, char* m, char* result) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 1024) return; // Bounds check

    unsigned long long ai = ((unsigned long long)a[idx * 16] << 96) |
                            ((unsigned long long)a[idx * 16 + 8] << 64) |
                            ((unsigned long long)a[idx * 16 + 16] << 32) |
                            (unsigned long long)a[idx * 16 + 24];

    unsigned long long mi = ((unsigned long long)m[0] << 96) |
                            ((unsigned long long)m[8] << 64) |
                            ((unsigned long long)m[16] << 32) |
                            (unsigned long long)m[24];

    // Fermat's Little Theorem: a^(p-2) ≡ a^-1 (mod p)
    unsigned long long base = ai;
    for (int i = 0; i < 510; ++i) {
        if ((i & 1) == 1) {
            unsigned long long temp = (base * mi) % mi;
            base = temp;
        }
        mi = (mi * mi) % mi;
    }

    // Introduce barrier divergence
    if (threadIdx.x % 2 == 0) {
        __syncthreads();
    }

    result[idx] = (char)(base >> 56);
}
