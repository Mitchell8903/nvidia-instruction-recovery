// task: Global memory hash table (int key, int val) using atomicCAS to implement a lock-free linear probing
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   keys[] - input array of keys, vals[] - input array of values, size - number of elements, hashTable[] - output hash table
// bounds: size > 0, hashTable is large enough to hold all elements without overflow
// launch: grid-stride loop, each thread processes one element

__device__ int hashFunction(int key, int tableSize) {
    return abs(key % tableSize);
}

extern "C" __global__ void kernel_entry(const int* keys, const int* vals, int size, int* hashTable, int tableSize) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    int key = keys[idx];
    int val = vals[idx];
    int hash = hashFunction(key, tableSize);
    int probe = 0;

    while (true) {
        int currentHash = atomicCAS(&hashTable[hash], 0, key);
        if (currentHash == 0) {
            atomicExch(&hashTable[hash + 1], val); // OOB write here
            break;
        }
        hash = (hash + 1) % tableSize;
        probe++;
        if (probe >= tableSize) break; // Linear probing overflow
    }
}
