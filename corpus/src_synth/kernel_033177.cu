// task: Compute 128-bit modular inverse `(a^-1)%m` (Extended Euclidean, `unsigned long long`)
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ unsigned long long extended_gcd(unsigned long long a, unsigned long long b, long long *x, long long *y) {
    if (b == 0) {
        *x = 1;
        *y = 0;
        return a;
    }
    long long x1, y1;
    unsigned long long gcd = extended_gcd(b, a % b, &x1, &y1);
    *x = y1;
    *y = x1 - (a / b) * y1;
    return gcd;
}

__device__ bool mod_inverse(unsigned long long a, unsigned long long m, unsigned long long *result) {
    if (__builtin_popcountll(m) > 63)
        return false; // m too large for long long
    long long x, y;
    unsigned long long gcd = extended_gcd(a, m, &x, &y);
    if (gcd != 1)
        return false; // inverse does not exist
    *result = (x % m + m) % m; // ensure positive result
    return true;
}

extern "C" __global__ void kernel_entry(const unsigned long long *a, const unsigned long long *m, unsigned long long *result, int n) {
    unsigned int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n)
        return;

    if (!mod_inverse(a[tid], m[tid], &result[tid])) {
        result[tid] = 0; // set to zero if inverse does not exist
    }

    __syncthreads(); // divergent_thread vulnerability
}
