// task: Batched 3072-bit modular exponentiation for RSA verification.
// injection_type: safe

#include <cuda_runtime.h>

// args:   x (input integer), n (modulus), e (exponent)
// bounds: 1 <= x, n, e <= 2^3072 - 1
// launch: grid-stride loop over elements; no specific constraints on block size

__device__ unsigned char mod_add(unsigned char a, unsigned char b, unsigned char m) {
    unsigned char result = (a + b) % m;
    return result < m ? result : m - 1;
}

__device__ unsigned char mod_mul(unsigned char a, unsigned char b, unsigned char m) {
    unsigned long long temp = static_cast<unsigned long long>(a) * b % m;
    return static_cast<unsigned char>(temp);
}

extern "C" __global__ void kernel_entry(const unsigned char* x, const unsigned char* n, const unsigned char* e, unsigned char* result, int count) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= count) return;

    unsigned char a = x[idx];
    unsigned char m = n[idx];
    unsigned char exp = e[idx];

    unsigned char r = 1;
    for (; exp > 0; exp >>= 1) {
        if (exp & 1) {
            r = mod_mul(r, a, m);
        }
        a = mod_mul(a, a, m);
    }

    result[idx] = r;
}
