// task: Compute 1024-bit Miller-Rabin primality test (single iteration, arbitrary precision)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   n - 64-bit number to test for primality
// bounds: n > 1
// launch: grid stride loop with automatic bounds checking

extern "C" __global__ void kernel_entry(unsigned long long* n) {
    unsigned long long num = *n;
    if (num <= 1) return;

    if (num % 2 == 0 || num % 3 == 0) {
        *n = 0; // Composite
        return;
    }

    unsigned long long d = 5;
    while (d * d <= num) {
        if (num % d == 0 || num % (d + 2) == 0) {
            *n = 0; // Composite
            return;
        }
        d += 6;
    }

    *n = 1; // Prime
}
