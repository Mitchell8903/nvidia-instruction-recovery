// task: Double hashing delete (int key) with tombstone marking using atomicExch
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   key - int to be deleted from hash table
// bounds: hash table size is power of 2, keys are unique, tombstones exist
// launch: grid-stride loop, one thread per slot

__device__ bool is_valid(int value) {
    return value != 0 && value != INT_MIN;
}

extern "C" __global__ void kernel_entry(int* hash_table, int key, int table_size) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= table_size) return;

    int tombstone = INT_MIN;
    while (is_valid(hash_table[index])) {
        if (hash_table[index] == key) {
            atomicExch(&hash_table[index], tombstone);
            return;
        }
        index = (index + 1) % table_size; // Shift write index by -1
    }
}
