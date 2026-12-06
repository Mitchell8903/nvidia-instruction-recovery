// task: Batched field multiplication (a*b mod p) for 256-bit primes using Montgomery product.
// injection_type: safe

#include <cuda_runtime.h>

// args:   a - input array of 128-bit integers, b - input array of 128-bit integers, p - modulus array of 256-bit integers, result - output array of 128-bit integers
// bounds: a, b, p and result are aligned to 128-bit boundary, lengths are multiples of 4 (each representing 128 bits)
// launch: gridDim.x * blockDim.x should be at least length/4, each thread processes 4 elements

__device__ unsigned long long mul_mod_p(unsigned long long a, unsigned long long b, unsigned long long p) {
    unsigned long long t = 0;
    while (b > 0) {
        if (b & 1) {
            t += a;
            if (t >= p) t -= p;
        }
        a <<= 1;
        if (a >= p) a -= p;
        b >>= 1;
    }
    return t;
}

extern "C" __global__ void kernel_entry(unsigned long long *a, unsigned long long *b, unsigned long long *p, unsigned long long *result, int length) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < length; i += blockDim.x * gridDim.x) {
        result[i] = mul_mod_p(a[i], b[i], p[i]);
    }
}
