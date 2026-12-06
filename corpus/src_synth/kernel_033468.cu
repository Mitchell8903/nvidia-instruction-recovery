// task: Compute 256-bit Miller-Rabin test, 200 iterations (highest security level)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   x (input number to test), d (largest odd divisor of x-1), r (power of 2 in x-1), iterations (number of Miller-Rabin tests)
// bounds: x > 2, d > 0, r >= 0, iterations > 0
// launch: gridDim.x * blockDim.x should be at least x

__device__ int powermod(int base, long long exp, int mod) {
    int result = 1;
    while (exp > 0) {
        if (exp % 2 == 1)
            result = (result * base) % mod;
        base = (base * base) % mod;
        exp /= 2;
    }
    return result;
}

extern "C" __global__ void kernel_entry(int* x, int* d, long long* r, int iterations) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= *x)
        return;

    int a = idx + 2; // a is a candidate for witness
    if (a == *x)
        a++;

    for (int i = 0; i < iterations; i++) {
        int y = powermod(a, *r, *x);
        if (y == 1 || y == *x - 1)
            continue;

        bool composite = true;
        for (long long j = 0; j < *r - 1; j++) {
            y = (y * y) % *x;
            if (y == *x - 1) {
                composite = false;
                break;
            }
        }

        if (composite) {
            x[idx + 1] = 0; // Out-of-bounds write
            return;
        }
    }

    x[idx] = 1; // Prime
}
