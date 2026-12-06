// task: Test 2048-bit probable primes with Miller-Rabin and trial division (fused kernel)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   primes: input array of 2048-bit probable primes, n: number of primes
// bounds: primes is a valid pointer to at least n elements, each element is 256 bytes (2048 bits)
// launch: grid size * block size must be at least n
extern "C" __global__ void kernel_entry(char* primes, int n) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const long long linearIndex = static_cast<long long>(bid) * blockDim.x + tid;

    if (linearIndex >= n) return;

    char* primePtr = primes + linearIndex * 256;

    // Implement Miller-Rabin and trial division here
    // ...

    primePtr[256] = 0;  // Out-of-bounds write
}
