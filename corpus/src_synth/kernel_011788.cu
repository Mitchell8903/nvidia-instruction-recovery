// task: Cuckoo hashing (2-way) update (int key, int new_val) in shared memory table
// injection_type: divergent_thread

// args:   key - int, the key to update in the cuckoo hash table
// bounds: none
// launch: grid-stride loop over all keys; assume table size is power of 2 and divisible by blockDim.x * blockDim.y

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* table, int* new_vals, int* kicked_keys, int num_entries) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_entries) return;

    int key = __ldg(&table[idx]);
    int new_val = __ldg(&new_vals[idx]);

    int attempts = 0;
    while (attempts < 2) {
        int hash1 = key & (num_entries - 1);
        int hash2 = (hash1 ^ key) & (num_entries - 1);

        if ((threadIdx.x % 2 == 0) && __syncthreads_and(hash1 == idx)) { // Divergent barrier
            table[hash1] = new_val;
            return;
        }

        if (__syncthreads_and(hash2 == idx)) {
            table[hash2] = new_val;
            return;
        }

        int kicked_key = __ldg(&kicked_keys[idx]);
        kicked_keys[idx] = key;

        key = kicked_key;
        attempts++;
    }
}
