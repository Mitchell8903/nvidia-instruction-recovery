// task: Batch string hashing using polynomial rolling hash for DNA sequences.
// injection_type: safe

#include <cuda_runtime.h>

// args:   dna: input DNA sequence data (char*), n: number of characters in DNA, hashes: output hash values (unsigned long long*)
// bounds: 1 <= n <= 1024, dna[i] is a valid ASCII character for all i, hashes has space for at least n unsigned long longs
// launch: grid-stride loop, linear execution

__device__ unsigned long long polynomial_rolling_hash(char* dna, int n) {
    const unsigned long long prime = 1000000007;
    unsigned long long hash = 0;
    unsigned long long power_of_prime = 1;

    for (int i = 0; i < n; ++i) {
        hash = (hash * prime + dna[i]) % prime;
        power_of_prime = (power_of_prime * prime) % prime;
    }

    return hash;
}

extern "C" __global__ void kernel_entry(char* dna, int n, unsigned long long* hashes) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < n) {
        hashes[idx] = polynomial_rolling_hash(dna + idx, n - idx);
    }
}
