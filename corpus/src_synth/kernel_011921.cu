// task: Hash table (int key, int val) using a cryptographic hash function (e.g., simplified SHA) for keys
// injection_type: safe

#include <cuda_runtime.h>

// args:   key (int), value (int)
// bounds: grid size and block size are positive integers
// launch: kernel can be launched with any grid/block size

__device__ int hash_function(int key) {
    // Simplified SHA-like hash function for demonstration purposes
    int hash = 0;
    for (int i = 0; i < sizeof(key); ++i) {
        hash += ((unsigned char*)&key)[i];
    }
    return abs(hash);
}

extern "C" __global__ void kernel_entry(int* keys, int* vals, int* hash_table, int table_size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < table_size) {
        int key = keys[idx];
        int val = vals[idx];
        
        // Compute the hash
        int hash = hash_function(key);
        
        // Ensure hash is within bounds of the hash table
        hash = hash % table_size;
        
        // Store the value in the hash table
        hash_table[hash] = val;
    }
}
