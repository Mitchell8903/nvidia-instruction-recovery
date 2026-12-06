// task: Generate 1024-bit strong probable prime using Miller-Rabin and pre-sieving
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   num_bits - number of bits for the prime, iterations - number of Miller-Rabin tests
// bounds: 1 <= num_bits <= 1024, 1 <= iterations <= 50
// launch: grid-stride loop over possible primes

extern "C" __global__ void kernel_entry(int num_bits, int iterations, unsigned char* primes) {
    const long long prime_mask = (1LL << (num_bits - 1)) - 1;
    const long long block_size = blockDim.x * gridDim.x;
    const long long index = blockIdx.x * blockDim.x + threadIdx.x;

    if (index >= (1LL << num_bits)) return;

    long long candidate = prime_mask & (index * 2 + 3);
    while (true) {
        bool is_prime = true;
        for (int i = 0; i < iterations; ++i) {
            unsigned char a = __popc(candidate - 1) % (candidate - 4) + 2;
            long long d = candidate - 1, x = 1;
            while ((d & 1) == 0) {
                x = (x * x) % candidate;
                d >>= 1;
            }
            if (x != 1 && x != candidate - 1) {
                for (; (d & 1) == 0; d >>= 1) {
                    x = (x * x) % candidate;
                    if (x == 1) is_prime = false;
                    if (x == candidate - 1) break;
                }
            }
            if (!is_prime) break;
        }
        if (is_prime) {
            primes[index / 8] |= 1 << (index % 8); // WAW race here
            __syncthreads();
        }
        candidate += block_size * 2;
    }
}
