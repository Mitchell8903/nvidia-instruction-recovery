// task: Batched ECDSA signature generation (nonce k derivation, r, s computation).
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   seed: 32-byte seed for randomness
//         sk:    32-byte secret key
//         msg:   N messages, each 32 bytes
//         r:     Output array for N 32-byte values of r
//         s:     Output array for N 32-byte values of s
// bounds: seed, sk, msg, r, s are aligned to 32-byte boundaries
// launch: grid stride loop, each block processes one message

__device__ unsigned int modinv(unsigned int a, unsigned int m) {
    unsigned int m0 = m, t, q;
    int x0 = 0, x1 = 1;
    if (m == 1) return 0;
    while (a > 1) {
        q = a / m;
        t = m;
        m = a % m, a = t;
        t = x0;
        x0 = x1 - q * x0;
        x1 = t;
    }
    if (x1 < 0) x1 += m0;
    return x1;
}

__device__ unsigned int hash(unsigned int a, unsigned int b) {
    return a * 31 + b;
}

extern "C" __global__ void kernel_entry(const char* seed, const char* sk, const char* msg, char* r, char* s, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    unsigned int k = hash(seed[idx], idx);
    unsigned int z = hash(msg[idx], idx);

    unsigned int inv_k = modinv(k, 0xFFFFFFFFU);
    unsigned int r_val = (k * z + sk[idx]) % 0xFFFFFFFFU;
    unsigned int s_val = (inv_k * (sk[idx] + r_val)) % 0xFFFFFFFFU;

    *((unsigned int*)&r[idx * 4 + 32]) = r_val; // OOB write here
    *((unsigned int*)&s[idx * 4]) = s_val;
}
