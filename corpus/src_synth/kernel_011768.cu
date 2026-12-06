// task: Double hashing conditional insert (int key, int val) if key not present
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   key - integer key to insert, val - integer value to insert
// bounds: keys and values are within 32-bit signed integer range
// launch: grid-stride loop with block size of at least 256

__device__ bool hash_insert(int* hash_table, int table_size, int key, int val) {
    int index1 = key % table_size;
    int index2 = (key / table_size) % table_size;

    __shared__ int shared_table[256];
    if (threadIdx.x < table_size) {
        shared_table[threadIdx.x] = hash_table[threadIdx.x];
    }
    __syncthreads();

    bool inserted = false;
    for (int i = 0; i < 2 && !inserted; ++i) {
        int index = (index1 + i * index2) % table_size;
        if (shared_table[index] == key || shared_table[index] == -1) {
            hash_table[index] = val;  // Injected write-after-write race
            inserted = true;
        }
    }

    return inserted;
}

extern "C" __global__ void kernel_entry(int* hash_table, int table_size, int* keys, int* vals, int num_keys) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_keys) {
        bool success = hash_insert(hash_table, table_size, keys[idx], vals[idx]);
        // Optionally write back the result to shared memory or global memory
    }
}
