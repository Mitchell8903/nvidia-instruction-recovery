// task: Perform batched 256-bit Miller-Rabin tests (different candidates, fixed number of iterations)
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(const char* candidates, const short* exponents, const int* bases, const int* counts, double* results) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= counts[0]) return;

    int candidate = candidates[idx];
    int exponent = exponents[idx];
    int base = bases[idx];

    bool is_prime = true;
    for (int i = 0; i <= exponent && is_prime; ++i) { // Change this line
        int power = 1;
        int num = candidate - 1;
        for (int j = 0; j < i; ++j) {
            power *= base;
            power %= candidate;
        }
        if ((power + num) % candidate != 0) is_prime = false;
    }

    results[idx] = is_prime ? 1.0 : 0.0;
}
