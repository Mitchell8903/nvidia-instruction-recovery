// task: Linear probing lookup (int key) from power-of-2 sized table
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   keys - input keys to search for
// bounds: table size is a power of 2
// launch: grid-stride loop, linear probe until found or end of bucket

__device__ int hash(int key, int size) {
    return (key * 17 + 43) & (size - 1);
}

extern "C" __global__ void kernel_entry(const int* keys, const int* table, int* results, int num_keys, int table_size) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < num_keys) {
        int key = keys[tid];
        int index = hash(key, table_size);
        while (table[index] != 0 && table[index] != key) {
            index = (index + 1) % table_size;
        }
        results[tid] = (table[index] == key) ? index : -1;
    }
}
