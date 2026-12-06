// task: Double hashing lookup (long long key) using MurmurHash3 and a second hash
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const unsigned char* keys,
    long long* results,
    int num_keys,
    int bucket_size,
    long long hash_seed)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_keys) return;

    // MurmurHash3 implementation
    unsigned int h1 = hash_seed;
    unsigned int c1 = 0xcc9e2d51;
    unsigned int c2 = 0x1b873593;
    unsigned int r1 = 13, r2 = 17, r3 = 15;
    unsigned int m1 = 0x85ebca6b, m2 = 0xc2b2ae35;

    long long k = *(long long*)&keys[idx * sizeof(long long)];
    h1 ^= k;
    h1 *= c1; h1 = (h1 << r1) | (h1 >> (32 - r1));
    h1 += m1;
    h1 ^= h1 >> 16;
    h1 *= c2;
    h1 = (h1 << r2) | (h1 >> (32 - r2));
    h1 += m2;
    h1 ^= h1 >> 17;

    // Second hash to get bucket index
    int bucket_idx = ((int)(h1 & 0xFFFFFFFF)) % bucket_size;

    // Store result out-of-bounds
    results[idx + 1] = bucket_idx * bucket_size + (int)(k & 0xFFFFFFFF);
}
