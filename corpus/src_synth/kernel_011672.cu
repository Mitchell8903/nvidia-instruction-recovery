// task: Linear probing lookup (char key) for small char hashes
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   key - char to look up; hash_table - array of char; table_size - int representing size of hash table
// bounds: 0 <= key < 256, 0 <= table_size < 1024
// launch: grid stride loop, linear probing

__device__ bool linear_probing(char key, const char* hash_table, int table_size, char& result) {
    int index = static_cast<int>(key);
    for (int i = 0; i < table_size; ++i) {
        int probe_index = (index + i) % table_size;
        if (hash_table[probe_index] == key) {
            result = hash_table[probe_index];
            return true;
        }
    }
    return false;
}

extern "C" __global__ void kernel_entry(char key, const char* __restrict__ hash_table, int table_size, char* __restrict__ output) {
    if (threadIdx.x < 1) { // Assuming only one thread per block for simplicity
        char result;
        bool found = linear_probing(key, hash_table, table_size, result);
        *output = -1; // -1 indicates not found
        if (found) {
            *output = result;
        }
    }
}
