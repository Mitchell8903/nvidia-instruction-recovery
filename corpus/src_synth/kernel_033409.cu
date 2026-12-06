// task: Compute 256-bit Miller-Rabin test, 100 iterations (very high confidence)
// injection_type: safe

#include <cuda_runtime.h>

// args:   n - input number to test, d - largest odd divisor of (n-1), a - base for the test
// bounds: n > 2 and is odd, d >= 0 and is odd, a >= 2
// launch: grid-stride loop with at least 4 threads per block

__device__ bool miller_rabin_test(unsigned long long n, unsigned long long d, int a) {
    if (n <= 3 || d == 0) return false;
    if (n % 2 == 0) return false;

    unsigned long long x = 1ULL << 62; // a^d mod n
    for (; d > 1; d >>= 1) {
        if ((d & 1) != 0)
            x = (x * x * a) % n;
        else
            x = (x * x) % n;
    }

    return (x == 1 || x == n - 1);
}

extern "C" __global__ void kernel_entry(unsigned long long* results, unsigned long long* numbers, int num_numbers) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < num_numbers; i += blockDim.x * gridDim.x) {
        unsigned long long n = numbers[i];
        if (n <= 1) {
            results[i] = 0;
            continue;
        }

        int a[] = {2, 3, 5, 7, 11, 13, 17, 19, 23, 29};
        bool is_prime = true;
        for (int j = 0; j < 10 && is_prime; ++j) {
            unsigned long long d = n - 1;
            int base = a[j];
            while (d % 2 == 0)
                d /= 2;
            if (!miller_rabin_test(n, d, base)) {
                is_prime = false;
            }
        }

        results[i] = is_prime ? 1 : 0;
    }
}
