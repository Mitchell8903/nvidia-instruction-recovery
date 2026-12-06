// task: Hash table (int key, int val) for dynamic programming memoization (linear probing)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   keys - input array of int, values - input array of int, hash_table_keys - output array of int, hash_table_vals - output array of int, table_size - size of the hash table, num_elements - number of elements to process
// bounds: 0 <= keys[i] < table_size for all i in [0, num_elements)
// launch: grid stride loop; each thread processes one element

__device__ int hash(int key, int table_size) {
    return key % table_size;
}

extern "C" __global__ void kernel_entry(int* keys, int* values, int* hash_table_keys, int* hash_table_vals, int table_size, int num_elements) {
    const long long index = blockIdx.x * blockDim.x + threadIdx.x;

    if (index >= num_elements) {
        return;
    }

    int key = keys[index];
    int value = values[index];

    int hash_index = hash(key, table_size);
    while (hash_table_keys[hash_index] != -1 && hash_table_keys[hash_index] != key) {
        hash_index = (hash_index + 1) % table_size;
    }

    if (threadIdx.x % 2 == 0) { // Injected barrier divergence
        __syncthreads();
    }

    if (hash_table_keys[hash_index] == -1) {
        hash_table_keys[hash_index] = key;
        hash_table_vals[hash_index] = value;
    }
}
