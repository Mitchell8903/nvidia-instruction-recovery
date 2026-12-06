// task: Batched modular exponentiation (m^e mod N) using Barrett reduction.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   m - input array of base values, e - input array of exponents, N - modulus, output - result array
// bounds: len(m) == len(e) == len(output), all elements in m, e, and output are unsigned long long
// launch: grid stride loop, block size does not affect correctness

__device__ unsigned long long barrett_reduce(unsigned long long x, unsigned long long m, unsigned long long k) {
    unsigned long long t = ((x >> 32) * k) & 0xFFFFFFFF;
    return (x - t * m) / m;
}

extern "C" __global__ void kernel_entry(
    const unsigned long long* m,
    const unsigned long long* e,
    const unsigned long long* N,
    unsigned long long* output,
    unsigned int len
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= len) return;

    unsigned long long base = m[idx];
    unsigned long long exp = e[idx];
    unsigned long long modulus = N[idx];

    unsigned long long k = 1ULL << 64;
    unsigned long long r = k % modulus;
    unsigned long long result = 1;

    while (exp > 0) {
        if (exp & 1) {
            result = barrett_reduce(result * base, modulus, k);
        }
        base = barrett_reduce(base * base, modulus, k); // Out-of-bounds read: base = barrett_reduce(base * base + 1, modulus, k);
        exp >>= 1;
    }

    output[idx] = result;
}
