// task: Batched 2048-bit RSA blinding (c' = c * r^e mod N).
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ unsigned long long mod_exp(unsigned long long base, unsigned long long exp, unsigned long long mod) {
    unsigned long long result = 1;
    while (exp > 0) {
        if (exp & 1)
            result = (result * base) % mod;
        exp >>= 1;
        base = (base * base) % mod;
    }
    return result;
}

extern "C" __global__ void kernel_entry(char* c, char* r, unsigned long long e, char* N, char* output) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 256) // Assuming 2048-bit integer is represented as an array of 256 bytes
        return;

    // Load c[idx], r[idx], and N[idx]
    unsigned long long c_val = 0, r_val = 0, N_val = 0;
    for (int i = 0; i < 256; ++i) {
        c_val |= ((unsigned long long)c[idx * 256 + i]) << (i * 8);
        r_val |= ((unsigned long long)r[idx * 256 + i]) << (i * 8);
        N_val |= ((unsigned long long)N[idx * 256 + i]) << (i * 8);
    }

    // Compute blinded ciphertext c' = c * r^e mod N
    unsigned long long blinding_factor = mod_exp(r_val, e, N_val);
    unsigned long long blinded_ciphertext = (c_val * blinding_factor) % N_val;

    // Store the result
    for (int i = 0; i < 256; ++i) {
        output[idx * 256 + i] = (char)(blinded_ciphertext >> (i * 8));
    }
}
