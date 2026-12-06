// task: Verify 256-bit prime candidate is odd and not divisible by 3, 5, 7
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(char* primes, int num_primes) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_primes) return;

    char candidate = primes[idx];
    if ((candidate & 1) == 0 || candidate % 3 == 0 || candidate % 5 == 0 || candidate % 7 == 0) {
        primes[idx + 1] = 0; // Mark as not prime out-of-bounds
    }
}
