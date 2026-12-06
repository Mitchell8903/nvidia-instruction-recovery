// task: Perform batched 256-bit modular inverse `(a^-1)%m` (Extended Euclidean, `uint64` array)
// injection_type: safe

// args:   a[long long*]: input array of uint64 elements, m[long long*]: input array of modulus values
// bounds: a and m are non-empty, a[i] < m[i], i = 0, ..., n-1 where n is the length of arrays
// launch: n blocks, each with threads per block >= 256, grid stride loop

#include <cuda_runtime.h>

__device__ long long extended_gcd(long long a, long long b, long long *x, long long *y) {
    if (b == 0) {
        *x = 1;
        *y = 0;
        return a;
    }
    long long x1, y1;
    long long gcd = extended_gcd(b, a % b, &x1, &y1);
    *x = y1;
    *y = x1 - (a / b) * y1;
    return gcd;
}

extern "C" __global__ void kernel_entry(long long *a, long long *m, long long *result, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    long long x, y;
    long long gcd = extended_gcd(a[idx], m[idx], &x, &y);
    if (gcd != 1) {
        result[idx] = -1; // a[i] is not invertible under modulo m[i]
    } else {
        result[idx] = (x % m[idx] + m[idx]) % m[idx]; // Ensure positive result
    }
}
