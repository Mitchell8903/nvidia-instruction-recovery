// task: Hash table (int key, int val) where values are pointers to other data structures
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   hashTable - pointer to the hash table on device
//         key - the key to search for
//         val - output parameter to store the value associated with the key
// bounds: hashTable is allocated and initialized, key is a valid integer
// launch: kernel must be launched with at least one block of at least one thread
extern "C" __global__ void kernel_entry(int* hashTable, int key, int* val) {
    // Calculate the index for the given key in the hash table
    long long idx = key % gridDim.x * blockDim.x + threadIdx.x;

    // Bounds check to ensure we don't access out-of-bounds memory
    if (idx >= gridDim.x * blockDim.x) return;

    // Shared memory to store the value associated with the key
    __shared__ int sharedVal;
    sharedVal = 0;

    // Load the value from global memory into shared memory
    sharedVal = hashTable[idx];

    // Synchronize all threads in the block if idx is even, diverging otherwise
    if (idx % 2 == 0) {
        __syncthreads();
    }

    // Write the result back to global memory if we found a match
    if (idx == key) *val = sharedVal;
}
