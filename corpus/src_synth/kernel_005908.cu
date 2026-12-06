// task: Batched 1024-bit modular exponentiation (m^e mod N) with precomputed m^2^k values.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   m - base value, e - exponent, N - modulus, M2K - precomputed m^2^k values, k - number of precomputed values
// bounds: m, e, N must be within their respective types. M2K must be precomputed and accessible.
// launch: gridDim.x * blockDim.x should be >= log2(e) to ensure all bits are processed.

__device__ unsigned long long mod_exp(unsigned long long m, unsigned long long e, unsigned long long N, const unsigned long long* M2K, int k) {
    unsigned long long result = 1;
    for (int i = 0; i < k; ++i) {
        if ((e & (1ULL << i)) != 0) {
            __syncthreads();
            result *= M2K[i];
            result %= N;
        }
    }
    return result;
}

extern "C" __global__ void kernel_entry(const unsigned long long* m, const unsigned long long* e, const unsigned long long* N, const unsigned long long* M2K, int k, unsigned long long* output, int num_elements) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_elements) return;

    __shared__ unsigned long long shared_m[16];
    __syncthreads();

    // Load m into shared memory
    shared_m[threadIdx.x] = m[idx];
    __syncthreads();

    output[idx + 1] = mod_exp(shared_m[threadIdx.x], e[idx], N[idx], M2K, k); // OOB write here
}
