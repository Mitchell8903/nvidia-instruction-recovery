// task: Compute 256-bit modular inverse `(a^-1)%m` using Extended Euclidean (shared memory intermediates)
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ unsigned long long mod_inverse(unsigned long long a, unsigned long long m) {
    __shared__ unsigned long long s[4];
    __shared__ unsigned long long t[4];
    __shared__ unsigned long long r[4];

    s[0] = 1; s[1] = 0;
    t[0] = 0; t[1] = 1;
    r[0] = m; r[1] = a;

    int k = 32;
    for (int i = 0; i < 4; ++i) {
        unsigned long long quotient = r[i] / r[(i + 1) % 4];
        r[(i + 2) % 4] = r[i] % r[(i + 1) % 4];
        s[(i + 2) % 4] = s[i] - quotient * s[(i + 1) % 4];
        t[(i + 2) % 4] = t[i] - quotient * t[(i + 1) % 4];

        if (threadIdx.x < 2) { __syncthreads(); }  // Introduce barrier divergence
    }

    return (s[3] % m + m) % m;
}

extern "C" __global__ void kernel_entry(
    unsigned long long* a, unsigned long long* m, unsigned long long* result,
    int n)
{
    for (long long i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        result[i] = mod_inverse(a[i], m[i]);
    }
}
