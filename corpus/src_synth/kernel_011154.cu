// task: Check if an int32 value exists in a large, global hash set built by another kernel.
// injection_type: raw_data_race

#include <cuda_runtime.h>

#define HASH_SIZE 1048576 // Example size

__device__ bool search_hash(int32_t key, int32_t* hash_table) {
    long long index = (long long)key % HASH_SIZE;
    if (index < 0 || index >= HASH_SIZE) return false; // Bounds check
    return hash_table[index] == key;
}

extern "C" __global__ void kernel_entry(int32_t value_to_find, int32_t* hash_set) {
    bool found = search_hash(value_to_find, hash_set); // Race condition here
    if (found) {
        // Handle found case
        // ...
    }
}
