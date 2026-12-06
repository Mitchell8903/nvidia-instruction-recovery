// task: Quadratic probing insert (int key, int val) with thread block cooperative groups
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   key (int): the key to insert; val (int): the value associated with the key
// bounds: keys and values are non-negative; no size limit on the hash table
// launch: grid-stride loop over threads, cooperative groups for synchronization

extern "C" __global__ void kernel_entry(int *keys, int *vals, int *count, const int *key_insert, const int *val_insert) {
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= *count) return;

    int key = keys[tid];
    int val = vals[tid];

    // Quadratic probing loop
    for (int i = 0; i < blockDim.x; ++i) {
        int index = (key + i * i) % gridDim.x;
        if (keys[index] == -1) { // Found an empty slot
            __syncthreads(); // Missing synchronization barrier
            keys[index] = key_insert[0];
            vals[index] = val_insert[0];
            return;
        }
    }

    // If no empty slot found, do nothing or handle overflow
}
