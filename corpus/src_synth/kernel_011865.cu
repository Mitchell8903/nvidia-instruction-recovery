// task: Lock-free linear probing hash table (int key, int val) with concurrent inserts only
// injection_type: safe

#include <cuda_runtime.h>

// args:   keys - input array of keys to insert
//         vals - input array of values corresponding to keys
//         size - size of the hash table
// bounds: size > 0, keys and vals are of length at least size
// launch: grid stride loop with full block utilization

__device__ int hash(int key, int size) {
    return abs(key % size);
}

extern "C" __global__ void kernel_entry(const int* keys, const int* vals, int* table_keys, int* table_vals, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        int key = keys[idx];
        int val = vals[idx];
        int hash_idx = hash(key, size);
        
        while (table_keys[hash_idx] != 0 && table_keys[hash_idx] != key) {
            __syncthreads();
            hash_idx = (hash_idx + 1) % size;
        }
        
        if (table_keys[hash_idx] == 0) {
            __syncthreads();
            table_keys[hash_idx] = key;
            table_vals[hash_idx] = val;
        }
    }
}
