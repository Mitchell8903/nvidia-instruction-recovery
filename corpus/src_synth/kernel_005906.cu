// task: Batched 1024-bit modular exponentiation (m^e mod N) for large exponent 'e'.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   m - input message, e - exponent, N - modulus
// bounds: m, e, N are positive integers with 0 <= m < N and 0 <= e < 2^1024
// launch: grid size = ceil(N/512), block size = 512

extern "C" __global__ void kernel_entry(const unsigned long long* m, const unsigned long long* e, const unsigned long long* N, unsigned long long* result) {
    extern __shared__ unsigned long long s[];
    
    unsigned int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx >= *N) return;

    // Initialize shared memory
    s[threadIdx.x] = 1ULL;
    // Removed the syncthreads() here

    for (long long i = 0; i < 1024; ++i) {
        unsigned int bit = (e[i / 64] >> (i % 64)) & 1;
        if (bit) {
            // s[threadIdx.x] = (s[threadIdx.x] * m + N) % N
            unsigned long long t0 = s[threadIdx.x] * m[idx];
            unsigned long long t1 = t0 < s[threadIdx.x] ? 1 : 0;
            unsigned long long t2 = t0 - ((t1 + t0) >> 64);
            s[threadIdx.x] = (t2 + N[idx]) % N[idx];
        }
    }

    __syncthreads(); // Added the syncthreads() here

    if (idx < *N) {
        result[idx] = s[threadIdx.x];
    }
}
