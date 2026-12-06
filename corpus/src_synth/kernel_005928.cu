// task: Batched field inversion (a^-1 mod p) using extended Euclidean algorithm for 384-bit primes.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   data - input/output array of 384-bit numbers, p - prime number for inversion, n - count of elements
// bounds: data must be a valid pointer to n elements, p must be a prime number and less than 2^384, n > 0
// launch: grid size and block size should match the number of elements n

__device__ long long ext_euclid(long long a, long long b, long long *x, long long *y) {
    if (b == 0) {
        *x = 1;
        *y = 0;
        return a;
    }
    long long x1, y1;
    long long gcd = ext_euclid(b, a % b, &x1, &y1);
    *x = y1;
    *y = x1 - (a / b) * y1;
    return gcd;
}

extern "C" __global__ void kernel_entry(long long *data, long long p, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        long long x, y;
        ext_euclid(data[idx], p, &x, &y); // Remove the check and synchronize barrier
        data[idx] = ((x % p + p) % p); // Ensure positive result
    }
}
