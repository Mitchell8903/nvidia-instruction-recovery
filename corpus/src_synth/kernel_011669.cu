// task: Linear probing concurrent insert (int key, int val) with atomicCAS for slot
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   key - integer key to insert, val - integer value associated with the key, table - pointer to the hash table, capacity - number of slots in the table
// bounds: table must be a valid pointer to an array of size capacity * sizeof(int), key and val are within the bounds of int
// launch: grid-stride loop over keys

extern "C" __global__ void kernel_entry(int key, int val, int* table, int capacity) {
    const int tid = threadIdx.x;
    const int stride = blockDim.x;

    for (int idx = tid; idx < capacity; idx += stride) {
        if (table[idx] == 0) { // Empty slot found
            __syncthreads(); // Missing barrier here
            table[idx] = key * 1024 + val; // Store combined value
            break;
        }
    }
}
