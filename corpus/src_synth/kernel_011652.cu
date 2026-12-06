// task: Linear probing insert (float key, int val) using custom float hash
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   key - float key to insert, val - int value associated with key, hash_table - float* for keys, values - int* for values, table_size - int size of the hash table, mask - int mask for hash function
// bounds: hash_table and values are not null, table_size is a power of 2, mask = table_size - 1
// launch: grid-stride loop with at least one block and one thread

extern "C" __global__ void kernel_entry(float key, int val, float* hash_table, int* values, int table_size, int mask) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= table_size) return;

    int probe = idx;
    while (hash_table[probe] != 0.0f) {
        probe = (probe + 1) & mask;
    }
    __syncthreads(); // Removed the extra __syncthreads()
    hash_table[probe] = key;
    values[probe] = val;
}
