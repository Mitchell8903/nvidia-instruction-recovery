// task: Hash table (struct_custom key, struct_custom val) insert with custom hash and equality functions
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   keys: array of keys to be inserted, values: array of corresponding values, size: number of elements in arrays, table: pointer to hash table, bucket_count: number of buckets in hash table, hash_func: function to compute hash value, eq_func: function to compare keys
// bounds: 0 <= i < size implies valid keys[i] and values[i], 0 <= hash_func(keys[i]) % bucket_count < bucket_count
// launch: kernel should be launched with grid size (bucket_count + 255) / 256, block size 256

extern "C" __global__ void kernel_entry(char* keys, char* values, int size, char* table, int bucket_count, unsigned long long (*hash_func)(const char*), bool (*eq_func)(const char*, const char*)) {
    unsigned int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= size) return;

    unsigned long long hash_value = hash_func(keys + tid);
    unsigned int bucket_index = hash_value % bucket_count;
    unsigned int index = bucket_index;

    // Find the end of the chain or a matching key
    while (true) {
        char* entry_key = table + index * 16; // Assuming each entry is 16 bytes: 8 for key, 4 for value offset, 4 for next pointer
        if (*entry_key == '\0') { // Empty slot found
            *entry_key = keys[tid];
            *(int*)(entry_key + 4) = index * 16; // Store the value offset (index of the entry)
            break;
        } else if (eq_func(entry_key, keys + tid)) { // Matching key found, update value
            int* value_offset_ptr = (int*)(entry_key + 4);
            char* value_entry = table + *value_offset_ptr;
            memcpy(value_entry + 8, values + tid, sizeof(char)); // Assuming value is a single byte for simplicity
            break;
        }
        index = *(unsigned int*)(entry_key + 12); // Load the next pointer
    }
}
