// task: Hash table (int key, int val) supporting range queries over keys (linear probing, sorted keys)
// injection_type: safe

#include <cuda_runtime.h>

// args:   table: hash table with sorted keys, key_min: minimum key, key_max: maximum key, query_keys: input keys to query, query_vals: output values corresponding to queries
// bounds: table_size > 0, key_min <= key_max, query_keys[i] in [key_min, key_max] for all i
// launch: grid-stride loop over query_keys
extern "C" __global__ void kernel_entry(int* table, int table_size, int key_min, int key_max, const int* query_keys, int query_count, int* query_vals) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= query_count) return;

    int key = query_keys[idx];
    if (key < key_min || key > key_max) {
        query_vals[idx] = -1; // Key out of range
        return;
    }

    int hash = key % table_size;
    for (int i = 0; i < table_size; ++i) {
        if (table[hash * 2] == key) { // Assuming each entry is a pair (key, val)
            query_vals[idx] = table[hash * 2 + 1];
            return;
        } else if (table[hash * 2] == -1) { // Empty slot
            query_vals[idx] = -1; // Key not found
            return;
        }
        hash = (hash + 1) % table_size; // Linear probing
    }

    query_vals[idx] = -1; // Key not found after full probe
}
