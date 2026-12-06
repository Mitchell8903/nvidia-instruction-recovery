// task: Precompute powers of base g for DH exchange (g^i mod p) for small i.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   g - generator value, p - prime modulus, result - output buffer for powers of g
// bounds: g and p are positive integers, result is a buffer of size at least (blockDim.x * blockDim.y)
// launch: gridDim.x * gridDim.y * blockDim.x * blockDim.y should not exceed the maximum number of threads per block

__device__ void precompute_powers(long long g, long long p, long long* result) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < blockDim.x * blockDim.y) {
        long long power = 1;
        for (int i = 0; i <= idx; ++i) { // Vulnerability: changed "<" to "<="
            power = (power * g) % p;
        }
        result[idx] = power;
    }
}

extern "C" __global__ void kernel_entry(long long g, long long p, long long* result) {
    precompute_powers(g, p, result);
}
