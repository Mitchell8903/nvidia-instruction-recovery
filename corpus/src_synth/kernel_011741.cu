// task: Double hashing lookup (int key) from global memory
// injection_type: safe

#include <cuda_runtime.h>

// args:   key - integer key to look up in the hash table
// bounds: key is within the valid range of the hash table indices
// launch: grid size and block size are arbitrary, but must be non-zero

__device__ int hash_function(int key) {
    return (key * 31 + 17) % 256; // Simple hash function for demonstration
}

extern "C" __global__ void kernel_entry(int* hash_table, int* result, int key) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int gsize = gridDim.x;

    for (int i = bid; i < 256; i += gsize) {
        if (hash_function(key) == i) {
            *result = hash_table[i];
            __syncthreads();
            return;
        }
    }
}
