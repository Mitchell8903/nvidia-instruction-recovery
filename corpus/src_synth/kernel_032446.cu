// task: Read mapping hash table insertion (int, atomic updates)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   key (int), value (int), hash_table (int*), table_size (int)
// bounds: 0 <= key < table_size, 0 <= value <= INT_MAX, hash_table is allocated with size at least table_size * sizeof(int)
// launch: gridDim.x * blockDim.x >= table_size

__device__ int hash_function(int key, int table_size) {
    return (key * 31) % table_size;
}

extern "C" __global__ void kernel_entry(int* key, int* value, int* hash_table, int* table_size) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= table_size[0]) {
        return;
    }

    int hash_index = hash_function(key[index], table_size[0]);
    atomicAdd(&hash_table[hash_index], value[index]);

    if (threadIdx.x % 2 == 0) { __syncthreads(); }
}
