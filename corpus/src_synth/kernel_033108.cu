// task: Compute 256-bit Miller-Rabin test, 20 iterations (arbitrary precision)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   n - input number to test for primality, p - base for Miller-Rabin test, result - output of test
// bounds: n >= 3, p >= 2, result is either 0 (composite) or 1 (prime)
// launch: grid-stride loop, one thread per candidate prime base up to 20

extern "C" __global__ void kernel_entry(char* n, char* p, int* result) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= 20) return;

    int num_bits = sizeof(n[0]) * 8;
    long long n_value = 0;
    for (int i = 0; i < num_bits; ++i) {
        n_value = (n_value << 1) | (n[i] & 1);
    }

    char prime_base = p[index];
    if (prime_base == 2 || prime_base == 3) {
        *result = 1;
        return;
    }

    long long d = n_value - 1;
    int s = 0;
    while ((d & 1) == 0) {
        d >>= 1;
        ++s;
    }

    for (int i = 0; i < s; ++i) {
        long long a_power = 1;
        long long a = prime_base % n_value;
        if (a <= 1 || a >= n_value - 2) continue;

        for (long long j = 0; j < i; ++j) {
            a_power = (a_power * a) % n_value;
        }

        if ((a_power == 1 || a_power == n_value - 1)) continue;

        bool composite = true;
        for (int k = 1; k < s - 1; ++k) {
            a_power = (a_power * a_power) % n_value;
            if (a_power == n_value - 1) {
                composite = false;
                break;
            }
        }

        if (!composite) continue;

        *result = 0;
        return;
    }

    // Injected OOB write
    int out_of_bounds_index = index + 1; // Out-of-bounds write
    n[out_of_bounds_index] = 0; // Example out-of-bounds write

    *result = 1;
}
