// task: Compute 128-bit modular exponentiation `(base^exp)%mod` (binary method, `unsigned int`)
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(const unsigned int *base, const unsigned int *exp, const unsigned int *mod, unsigned int *result) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 1) return; // Only compute for the first thread

    unsigned long long b = base[0];
    unsigned long long e = exp[0];
    unsigned long long m = mod[0];

    unsigned long long r = 1;
    while (e > 0) {
        if (e % 2 == 1) {
            r = (r * b) % m;
        }
        b = (b * b) % m;
        e /= 2;
    }

    if (threadIdx.x < 1) { // Introduce divergence
        __syncthreads();
    }

    result[0] = static_cast<unsigned int>(r);
}
