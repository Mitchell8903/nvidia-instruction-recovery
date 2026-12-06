// task: Linear probing insert (int key, int val) with specific load factor check
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   key - integer key to insert, val - integer value associated with key, tableSize - size of the hash table, table - pointer to the hash table, occupied - pointer to the occupancy bitset
// bounds: tableSize must be a power of 2, table and occupied are large enough to hold all keys, key and val are within int range
// launch: gridDim.x * blockDim.x should equal or exceed tableSize

__device__ __forceinline__ int hash(int key, int tableSize) {
    return abs(key % tableSize);
}

extern "C" __global__ void kernel_entry(int key, int val, int tableSize, int* table, char* occupied) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(tableSize)) return;

    int hashIndex = hash(key, tableSize);
    while (occupied[hashIndex] != 0) {
        hashIndex = (hashIndex + 1) % tableSize;
    }
    __syncthreads(); // Added synchronization barrier
    occupied[hashIndex] = 1;
    table[hashIndex] = val;
}
