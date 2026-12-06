// task: Batched hash table search `float` keys for existence
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   int *keys - input array of keys to search, int n - number of keys to search, int *hash_table - base address of hash table, int table_size - size of hash table, int *results - output array of results (0 if key not found, 1 if key found)
// bounds: n > 0, 0 <= keys[i] < table_size for all i in [0, n), table_size is a power of 2
// launch: grid stride loop with one block per item to search

__device__ bool hash_search(int key, int *hash_table, int table_size) {
    int index = key & (table_size - 1);
    if (hash_table[index] == key) {
        return true;
    }
    return false;
}

extern "C" __global__ void kernel_entry(const int *keys, int n, int *hash_table, int table_size, int *results) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        if (threadIdx.x % 2 == 0) { // divergent condition
            __syncthreads(); // barrier inside the branch
        }
        results[idx] = hash_search(keys[idx], hash_table, table_size);
    }
}
