// task: Linear probing insert (int4 key, int val) (struct key)
// injection_type: safe

#include <cuda_runtime.h>

// args:   key - 32-bit integer key to insert; val - 32-bit value to associate with the key; keys - array of keys; vals - array of values; size - number of elements in keys and vals arrays; mask - power-of-two minus one for modulo operation
// bounds: keys and vals are at least size + 1 in length, mask is a power of two minus one
// launch: grid stride loop with block size 256

extern "C" __global__ void kernel_entry(int key, int val, int* keys, int* vals, int size, int mask) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    int hash = (key & mask);
    while (keys[hash] != 0 && keys[hash] != key) {
        hash = (hash + 1) & mask;
    }
    if (keys[hash] == 0) {
        keys[hash] = key;
        vals[hash] = val;
    }
}
