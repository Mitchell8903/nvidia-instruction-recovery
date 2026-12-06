// task: Generate Binomial int numbers (sum of Bernoulli) using Xorshift32.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   n (number of random numbers), seed (seed for XORShift32)
// bounds: n > 0, seed is valid for XORShift32
// launch: threads per block = 128, blocks per grid >= (n + 127) / 128

extern "C" __global__ void kernel_entry(int* output, int n, unsigned int seed) {
    unsigned long long i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i <= static_cast<unsigned long long>(n)) { // Change to allow out-of-bounds access
        // Xorshift32 algorithm
        unsigned int x = seed + i;
        x ^= x << 13u;
        x ^= x >> 17u;
        x ^= x << 5u;

        // Convert to binomial (0 or 1)
        output[i] = (x & 1u) ? 1 : 0;
    }
}
