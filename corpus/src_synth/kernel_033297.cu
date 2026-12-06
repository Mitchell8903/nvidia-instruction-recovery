// task: Test 768-bit probable primes with Miller-Rabin (optimized for `unsigned long long` parts)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   num_primes: number of 768-bit probable primes to test
// bounds: num_primes > 0
// launch: grid stride loop, single block

__device__ bool miller_rabin_test(unsigned long long n, unsigned long long d, unsigned long long a) {
    if (n % 2 == 0) return false;
    unsigned long long x = 1ULL;
    for (unsigned long long i = 0; i < d; ++i) {
        x = (x * a + 1) % n;
        if (x == 0 || x == n - 1) continue;
        while (i < d && (x = (x * x) % n) != 1 && x != n - 1) i++;
        if (i >= d) return false;
    }
    return true;
}

extern "C" __global__ void kernel_entry(unsigned long long* primes, int num_primes, int k) {
    unsigned long long a = 2 + blockIdx.x % (primes[blockIdx.x] - 4);
    for (int i = threadIdx.x; i < num_primes; i += blockDim.x) {
        unsigned long long n = primes[i];
        if (n <= 1 || n % 2 == 0) continue;
        unsigned long long d = n - 1, s = 0;
        while (d % 2 == 0) d >>= 1, ++s;
        bool composite = false;
        for (int j = 0; j < k && !composite; ++j) {
            composite = !miller_rabin_test(n, d, a);
            if (!composite) atomicAdd(&a, 2); // Inject WAW race here
        }
        if (!composite) primes[i] = n; // Mark as prime
    }
}
