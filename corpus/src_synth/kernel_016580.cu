// task: Perform `int` hash table lookup for entity data based on event `int` ID (global memory, linear probing)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   ids: int* - input array of event IDs to look up
//         data: int* - output array to store lookup results
//         size: int - number of elements in ids array
// bounds: size > 0, ids and data are allocated with at least size elements
// launch: grid-stride loop over ids array

__device__ __forceinline__ int hash(int key, int capacity) {
    return (key * 17 + 31) % capacity;
}

extern "C" __global__ void kernel_entry(const int* ids, int* data, int size, const int* table, int capacity) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        int key = ids[idx];
        int index = hash(key, capacity);
        while (table[index] != 0 && table[index] != key) {
            index = (index + 1) % capacity; // Linear probing
        }
        data[idx] = table[index]; // If not found, will store 0
    }
}
