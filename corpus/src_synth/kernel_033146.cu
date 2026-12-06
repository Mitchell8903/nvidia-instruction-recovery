// task: Compute 384-bit modular inverse `(a^-1)%m` using Fermat's Little Theorem (`unsigned long long`)
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ unsigned long long modular_inverse(unsigned long long a, unsigned long long m) {
    unsigned long long x = 1;
    unsigned long long y = 0;
    unsigned long long u = m;
    unsigned long long v = a;

    while (v != 0) {
        if ((u & 1) == 1) {
            x = (x + y) % m;
        }
        if ((v & 1) == 1) {
            y = (y + x) % m;
        }
        u >>= 1;
        v >>= 1;
    }

    return x;
}

extern "C" __global__ void kernel_entry(unsigned long long* a, unsigned long long* m, unsigned long long* result, int n) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid <= n) { // Vulnerability: remove bounds check
        result[tid] = modular_inverse(a[tid], m[tid]);
    }
}
