// task: Compute 768-bit modular inverse `(a^-1)%m` using Fermat's Little Theorem (prime modulus)
// injection_type: safe

// args:   a: input value to find the inverse for, m: prime modulus
// bounds: a < m and m is prime
// launch: any grid/block config

#include <cuda_runtime.h>

__device__ unsigned long long modExp(unsigned long long base, unsigned long long exp, unsigned long long mod) {
    unsigned long long result = 1;
    while (exp > 0) {
        if (exp % 2 == 1)
            result = (result * base) % mod;
        base = (base * base) % mod;
        exp /= 2;
    }
    return result;
}

extern "C" __global__ void kernel_entry(unsigned long long* a, unsigned long long* m, unsigned long long* result) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < gridDim.x * blockDim.x && a[idx] >= 1 && a[idx] < m[idx]) {
        unsigned long long inv = modExp(a[idx], m[idx] - 2, m[idx]);
        result[idx] = inv;
    }
}
