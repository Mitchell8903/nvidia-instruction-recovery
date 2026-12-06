// task: Hash table (int key, int val) using atomicOr to mark a bitmask for presence
// injection_type: oob_read

#include <cuda_runtime.h>

#define TABLE_SIZE 1024

__device__ __forceinline__ void hash_table_set(int* table, int key, int value) {
    unsigned int index = (unsigned int)(key % TABLE_SIZE);
    atomicOr(table + index, 1 << value);
}

extern "C" __global__ void kernel_entry(int* table, const int* keys, const int* values, int n_keys) {
    for (long long i = blockIdx.x * blockDim.x + threadIdx.x; i < n_keys + 1; i += blockDim.x * gridDim.x) { // Injected out-of-bounds READ here
        hash_table_set(table, keys[i], values[i]);
    }
}
