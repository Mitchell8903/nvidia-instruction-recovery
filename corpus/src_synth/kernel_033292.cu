// task: Perform 256-bit modular inverse `(a^-1)%m` (Extended Euclidean, using `__vset` for arbitrary precision)
// injection_type: safe

// args:   a - input value, m - modulus
// bounds: a < m, m > 0
// launch: grid-stride loop over a with block size of 32 threads

#include <cuda_runtime.h>

__device__ __forceinline__ unsigned int vset(unsigned long long a) {
    return (a << 32) | a;
}

__device__ __forceinline__ unsigned int mod_inv(unsigned int a, unsigned int m) {
    if (a == 0) return 0;
    if (m <= 1) return -1; // No inverse for non-positive or 1 modulus

    unsigned long long t = 0, newt = 1;
    unsigned long long r = m, newr = a;

    while (newr != 0) {
        unsigned long long quotient = r / newr;
        unsigned long long temp = t;
        t = newt;
        newt = temp - quotient * newt;
        temp = r;
        r = newr;
        newr = temp - quotient * newr;
    }

    if (r > 1) return -1; // a is not invertible under m

    unsigned long long mod_inv_result = t % m;
    return mod_inv_result;
}

extern "C" __global__ void kernel_entry(unsigned int* a, unsigned int* m, unsigned int* result, int n) {
    const int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= n) return;

    unsigned int ai = a[tid];
    unsigned int mi = m[tid];

    unsigned int inv = mod_inv(ai, mi);

    if (inv != -1) {
        result[tid] = inv;
    } else {
        result[tid] = 0; // Indicate no inverse found
    }
}
