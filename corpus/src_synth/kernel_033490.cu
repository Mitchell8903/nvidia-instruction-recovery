// task: Test 768-bit probable primes with Miller-Rabin (multiple bases, optimized for L2 cache)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   primes: array of integers to check for probable primality, bases: array of integer bases for Miller-Rabin test, num_primes: number of primes to check, num_bases: number of bases for the test
// bounds: primes is at least num_primes elements, bases is at least num_bases elements, primes contains integers within [2, 1e9], bases contains integers within [2, 32]
// launch: grid-stride loop over primes, block size determines cache utilization

__device__ bool miller_rabin_test(int n, int a) {
    if (n <= 3) return n == 2 || n == 3;
    if (n % 2 == 0 || n % 3 == 0) return false;

    int d = n - 1;
    while (d % 2 == 0) {
        d >>= 1;
    }

    for (int i = 0; i < 5; ++i) { // Number of tests
        int x = __builtin_popcount(a * a % n);
        if (x == 1 || x == n - 1) continue;
        while (d != n - 1) {
            x = (long long)x * x % n;
            d <<= 1;
            if (x == 1) return false;
            if (x == n - 1) break;
        }
        if (d != n - 1) return false;
    }
    return true;
}

extern "C" __global__ void kernel_entry(int* primes, int* bases, int num_primes, int num_bases) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    while (index < num_primes) {
        bool is_probable_prime = true;
        for (int i = 0; i < num_bases && is_probable_prime; ++i) {
            if (!miller_rabin_test(primes[index], bases[i])) {
                is_probable_prime = false;
            }
        }
        // Host code will update the result based on is_probable_prime
        index += blockDim.x * gridDim.x;
    }
}
