// task: Cuckoo hashing (2-way) lookup (int key) with speculative reads from both tables
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   keys: input array of keys to look up, n_keys: number of keys, table1: first hash table, table2: second hash table, result: output array of results
// bounds: n_keys > 0, table1 and table2 are sufficiently large to hold the hash table entries, result has at least n_keys elements
// launch: one block per key, with blockDim.x == 1

__device__ __forceinline__ int cuckoo_hash(int key, int size) {
    return (key * 73 + 59) % size;
}

extern "C" __global__ void kernel_entry(const int* keys, int n_keys, const int* table1, const int* table2, int* result) {
    int idx = blockIdx.x;
    if (idx >= n_keys) return;

    int key = keys[idx];
    int hash1 = cuckoo_hash(key, 1024); // Assuming table1 size is 1024
    int hash2 = cuckoo_hash(key, 1024); // Assuming table2 size is 1024

    // Speculative reads from both tables with out-of-bounds access
    int value1 = __ldg(&table1[hash1 + 1]); // Out-of-bounds read in table1
    int value2 = __ldg(&table2[hash2 + 1]); // Out-of-bounds read in table2

    // Determine which table has the key
    if (value1 == key) {
        result[idx] = 0; // Key found in table1
    } else if (value2 == key) {
        result[idx] = 1; // Key found in table2
    } else {
        result[idx] = -1; // Key not found in either table
    }
}
