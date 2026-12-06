// task: Hash table (int key, int val) for graph node degree counting
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   keys: input array of integer keys, values: input array of integer values, size: number of elements in arrays
// bounds: keys and values must be at least 'size' long
// launch: requires grid stride loop over key array

__device__ int hash_function(int key, int table_size) {
    return abs(key) % table_size;
}

extern "C" __global__ void kernel_entry(const int* keys, const int* values, int* table, int size, int table_size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        int key = keys[idx];
        int value = values[idx];
        int hash_index = hash_function(key, table_size);
        
        // Atomic addition to handle collisions
        atomicAdd(&table[hash_index], value);
        __syncthreads();
    }
}
