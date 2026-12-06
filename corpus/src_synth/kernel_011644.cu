// task: Linear probing insert (unsigned int key, unsigned int val) with custom hash
// injection_type: safe

#include <cuda_runtime.h>

// args:   key - the key to insert; val - the value to insert
// bounds: None
// launch: Grid-stride loop for linear probing insertion

__device__ unsigned int hash(unsigned int key) {
    return (key * 2654435761u) % 1024;
}

extern "C" __global__ void kernel_entry(unsigned int* keys, unsigned int* vals, unsigned int* counts, unsigned int key, unsigned int val) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < counts[0]) {
        return; // Early exit for out-of-bounds indices
    }

    int hash_val = hash(key);
    while (true) {
        if (keys[hash_val] == 0u) { // Found an empty slot
            keys[hash_val] = key;
            vals[hash_val] = val;
            break;
        }
        hash_val = (hash_val + 1) % 1024; // Linear probing
    }
}
