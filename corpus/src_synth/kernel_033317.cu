// task: Compute 2048-bit modular exponentiation `(base^exp)%mod` (Montgomery, fixed exponent)
// injection_type: waw_data_race

#include <cuda_runtime.h>

#define WARP_SIZE 32

__device__ unsigned long long montgomery_reduce(unsigned long long x, unsigned long long m) {
    unsigned int r = 64;
    while (r > 0) {
        r -= WARP_SIZE;
        if ((x >> r) & 1ULL) {
            x += m << r;
        }
    }
    return x;
}

__device__ unsigned long long montgomery_mul(unsigned long long a, unsigned long long b, unsigned long long m) {
    unsigned long long res = 0;
    for (int i = 0; i < WARP_SIZE; ++i) {
        if (a & (1ULL << i)) {
            res += b << i;
            res = montgomery_reduce(res, m);
        }
    }
    return res;
}

extern "C" __global__ void kernel_entry(
    const unsigned long long *base,
    const unsigned long long *exp,
    const unsigned long long *mod,
    unsigned long long *result
) {
    const unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 2048 / sizeof(unsigned long long)) return;

    unsigned long long a = base[idx];
    unsigned long long e = exp[0];
    unsigned long long m = mod[0];

    unsigned long long res = 1ULL;
    for (unsigned int i = 63; i >= 0; --i) {
        if (e & (1ULL << i)) {
            res = montgomery_mul(res, a, m); // Removed atomicAdd
        }
        a = montgomery_mul(a, a, m);
    }

    result[idx] = res;
}
