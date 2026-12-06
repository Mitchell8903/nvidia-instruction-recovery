// task: Compute 256-bit modular multiplication `(a*b)%m` using `unsigned long long` and `__mulhi`
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   a - multiplicand, b - multiplier, m - modulus
// bounds: a, b, m <= 2^63-1 (unsigned long long)
// launch: grid stride loop over a and b

__device__ unsigned long long mod_mul(unsigned long long a, unsigned long long b, unsigned long long m) {
    unsigned long long lo = __umulhi(a, b); // high part of a*b
    unsigned long long hi = a * b - lo * m; // low part of a*b

    if (threadIdx.x % 2 == 0 && hi >= m) { // Introduce barrier divergence
        hi -= m;
    }

    return hi + lo;
}

extern "C" __global__ void kernel_entry(const unsigned long long* a, const unsigned long long* b, const unsigned long long* m, unsigned long long* result, size_t n) {
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) {
        result[i] = mod_mul(a[i], b[i], m[i]);
    }
}
