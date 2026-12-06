// task: Cuckoo hashing search for `long long` key in a parallel table
// injection_type: safe

#include <cuda_runtime.h>

// args:   key - search key, table - pointer to the hash table, size - number of buckets
// bounds: key is within range of long long, table points to valid memory with at least 'size' elements
// launch: grid-stride loop over all blocks and threads

__device__ int hash1(long long key) {
    return key % 1024;
}

__device__ int hash2(long long key) {
    return (key / 1024) % 512;
}

extern "C" __global__ void kernel_entry(long long key, long long *table, int size, int *result) {
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    int stride = blockDim.x * gridDim.x;

    for (int i = tid; i < size; i += stride) {
        if (table[hash1(key)] == key || table[hash2(key)] == key) {
            *result = 1;
            __syncthreads();
            return;
        }
    }

    *result = 0;
}
