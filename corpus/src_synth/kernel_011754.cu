// task: Double hashing insert (float key, float val) using custom float hashes
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   key - float key to hash
//         val - float value to store
// bounds: grid and block sizes must be positive integers
// launch: kernel should be launched with a 1D grid and 1D block, where the block size is a power of two
extern "C" __global__ void kernel_entry(float *keys, float *vals, int *hashes, int capacity) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= capacity) return;

    const float key = keys[idx];
    const float val = vals[idx];

    // Custom hash function
    unsigned int hash1 = __float_as_uint(key);
    hash1 += 0x9e3779b9;  // magic number for mixing
    hash1 ^= (hash1 >> 20);
    hash1 *= 0x9e3779b9;
    hash1 ^= (hash1 >> 20);

    unsigned int hash2 = __float_as_uint(val);
    hash2 += 0x9e3779b9;
    hash2 ^= (hash2 >> 20);
    hash2 *= 0x9e3779b9;
    hash2 ^= (hash2 >> 20);

    // Double hashing
    int i = hash1 % capacity;
    while (true) {
        if (keys[i] == key && vals[i] == val) {
            __syncthreads();
            return;  // already exists, nothing to do
        }
        if (keys[i] == 0.0f || vals[i] == 0.0f) {  // empty slot found
            keys[i + 1] = key;  // out-of-bounds read
            vals[i + 1] = val;
            hashes[i + 1] = hash2 % capacity;  // set second hash for lookup
            __syncthreads();
            return;
        }
        i = (i + hash2) % capacity;  // next bucket in chain
    }
}
