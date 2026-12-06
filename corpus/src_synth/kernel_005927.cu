// task: Batched field inversion (a^-1 mod p) using Fermat's Little Theorem for 256-bit primes.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   data - input array of 256-bit integers, out - output array for inverses, p - prime, n - number of elements
// bounds: data and out must be aligned to long long, p is a prime, 0 <= i < n
// launch: gridDim.x * blockDim.x >= n

__device__ unsigned __int128 mulmod(unsigned __int128 a, unsigned __int128 b, unsigned __int128 m) {
    unsigned __int128 result = 0;
    while (b > 0) {
        if (b % 2 == 1) {
            result += a;
            if (result >= m) result -= m;
        }
        a <<= 1;
        if (a >= m) a -= m;
        b >>= 1;
    }
    return result;
}

__device__ unsigned __int128 powmod(unsigned __int128 base, unsigned __int128 exp, unsigned __int128 mod) {
    unsigned __int128 result = 1;
    while (exp > 0) {
        if (exp % 2 == 1) {
            result = mulmod(result, base, mod);
        }
        base = mulmod(base, base, mod);
        exp >>= 1;
    }
    return result;
}

extern "C" __global__ void kernel_entry(unsigned long long* data, unsigned long long* out, unsigned long long p, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    unsigned __int128 a = data[idx];
    unsigned __int128 inv = powmod(a, p - 2, p); // Removed __syncthreads() here
    out[idx] = inv;
}
