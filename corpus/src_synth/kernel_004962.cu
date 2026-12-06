// task: Hash table search `long long` key, return associated `int` value
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   key (long long), hash_table (long long*), values (int*), table_size (int)
// bounds: key is within valid range for the hash function, hash_table and values are properly allocated and initialized
// launch: grid-stride loop over all threads

__device__ int find_hash(long long key, const long long* hash_table, int table_size) {
    int index = __umul24(key, 0x6dd15e); // Example hash function
    if (index < 0 || index >= table_size) return -1; // Bounds check
    while (hash_table[index] != key && hash_table[index] != 0) {
        index = (index + 1) % table_size;
        if (index == __umul24(key, 0x6dd15e)) break; // Prevent infinite loop
    }
    return index;
}

extern "C" __global__ void kernel_entry(long long key, const long long* hash_table, int* values, int table_size) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= 0 && tid < table_size) {
        int result_index = find_hash(key, hash_table, table_size);
        if (result_index != -1 && hash_table[result_index] == key) {
            values[tid] = values[result_index + 1]; // Out-of-bounds read
        } else {
            values[tid] = -1; // Key not found
        }
    }
}
