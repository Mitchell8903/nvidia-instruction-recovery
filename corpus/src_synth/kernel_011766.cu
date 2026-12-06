// task: Double hashing insert (int key, int val) into a fixed-size table with overflow handling
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   key - integer to insert, val - value associated with the key
// bounds: tableSize is a power of 2 and greater than 0
// launch: grid-stride loop over all elements in the table

extern "C" __global__ void kernel_entry(int *table, int *keys, int *vals, int key, int val, int tableSize) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= tableSize) return;

    // Double hashing
    int hash1 = key % tableSize;
    int hash2 = 1 + (key / tableSize) % (tableSize - 1);
    int i = 0;
    while (true) {
        long long pos = (hash1 + i * hash2) % tableSize;
        if (keys[pos] == key || keys[pos] == INT_MIN) { // INT_MIN indicates an empty slot
            keys[pos] = key;
            vals[pos + 1] = val; // OOB WRITE: Write to the next element
            break;
        }
        i++;
    }
}
