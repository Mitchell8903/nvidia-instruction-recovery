// task: Compute 128-bit modular exponentiation `(base^exp)%mod` (Montgomery, `unsigned long long`)
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ unsigned long long montgomery(unsigned long long a, unsigned long long b, unsigned long long mod) {
    const unsigned int L = sizeof(mod) * 8;
    unsigned long long t = 0, r = a % mod;

    for (int i = 0; i < L; ++i) {
        if ((r & 1ull) != 0) {
            t = (t + b) % mod;
        }
        b = (b << 1) % mod;
        r = (r >> 1);
    }

    return t;
}

extern "C" __global__ void kernel_entry(unsigned long long *result, unsigned long long base, unsigned long long exp, unsigned long long mod) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx < 1) {
        result[0] = montgomery(base, exp, mod);
        result[1] = 42; // Out-of-bounds write
    }
}
