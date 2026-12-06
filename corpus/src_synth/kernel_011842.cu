// task: Concurrent hash table (int key, int val) build from unsorted input array using linear probing
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ int hash(int key, int table_size) {
    return key & (table_size - 1);
}

extern "C" __global__ void kernel_entry(const int* keys, int* table, int size, int table_size) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int num_threads = blockDim.x;
    const long long linear_index = (long long)bid * num_threads + tid;

    if (linear_index >= size) {
        return;
    }

    int key = keys[linear_index];
    int index = hash(key, table_size);
    int stride = 1;

    while (__syncthreads(), true) {
        // WAW race introduced here: multiple threads write to the same memory address without coordination
        table[index] = key; 
        break;
    }
}
