// task: Double hashing insert (int key, int val) into shared memory table
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   key - integer key to be hashed and inserted, val - integer value to store, table - shared memory pointer to the hash table, size - size of the hash table
// bounds: table must be at least twice as large as the expected number of entries to avoid collisions, size must be a power of 2 for optimal hashing, key and val are within int range
// launch: grid-stride loop over all keys; each thread handles one key

extern "C" __global__ void kernel_entry(int key, int val, int* table, int size) {
    const int tid = threadIdx.x;
    int index1 = key % size;
    int index2 = (key / size) % size;

    // bounds check
    if (tid >= gridDim.x * blockDim.x || index1 >= size || index2 >= size) return;

    // double hashing insert
    __shared__ int shared_table[256]; // shared memory table, size must be power of 2 and at least twice the size of the hash table

    // initialize shared memory
    if (tid < size) {
        shared_table[tid] = -1; // -1 indicates empty slot
    }
    __syncthreads();

    while (shared_table[index1] != -1 && shared_table[index2] != -1) {
        index1 = (index1 + 1) % size;
        index2 = (index2 + 1) % size;
    }

    if (shared_table[index1] == -1) {
        shared_table[index1] = key;
        table[tid] = val; // store value in global memory
    } else if (shared_table[index2] == -1) {
        shared_table[index2] = key;
        table[tid + size] = val; // store value in global memory
    }

    __syncthreads();
}
