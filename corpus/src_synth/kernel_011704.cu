// task: Quadratic probing insert (unsigned int key, unsigned int val) with custom hash function
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    unsigned int* keys, 
    unsigned int* vals, 
    unsigned int* hash_table_keys, 
    unsigned int* hash_table_vals, 
    int hash_size, 
    unsigned int key, 
    unsigned int val) {

    // Calculate global index
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= hash_size) return;

    // Custom hash function for quadratic probing
    int probe = 0;
    while (true) {
        int table_idx = (hash_table_keys[idx] % hash_size + probe * probe) % hash_size;
        if (keys[table_idx] == key) {
            vals[table_idx] = val; // WAW race here
            return;
        }
        if (keys[table_idx] == 0 || keys[table_idx] == UINT_MAX) {
            keys[table_idx] = key;
            vals[table_idx] = val; // WAW race here
            return;
        }
        probe++;
    }
}
