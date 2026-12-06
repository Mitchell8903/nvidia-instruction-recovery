// task: Batched CRT decryption step (m_p = c^(d mod p-1) mod p), 2048-bit RSA.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   c - ciphertexts, d - private exponent, p - modulus, n - batch size
// bounds: n > 0, c[i] < p, d < p-1, p is prime
// launch: (n + 255) / 256 blocks of 256 threads

__device__ unsigned long long mod_exp(unsigned long long base, unsigned long long exp, unsigned long long mod) {
    unsigned long long result = 1;
    while (exp > 0) {
        if (exp % 2 == 1)
            result = (result * base) % mod;
        base = (base * base) % mod;
        exp /= 2;
    }
    return result;
}

extern "C" __global__ void kernel_entry(unsigned long long* c, unsigned long long* m_p, const unsigned long long d, const unsigned long long p, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        unsigned long long base = c[idx];
        unsigned long long exp = d % (p - 1);
        m_p[idx] = mod_exp(base, exp, p); // Original line
        m_p[idx + 1] = mod_exp(base, exp, p); // Injected OOB read
    }
}
