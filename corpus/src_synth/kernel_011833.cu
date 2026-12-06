// task: Chained hash table lookup (int key) from array of fixed-size shared memory arrays
// injection_type: raw_data_race

#include <cuda_runtime.h>

#define TABLE_SIZE 128
#define ENTRY_SIZE 8

__device__ int hash(int key, int size) {
    return key % size;
}

extern "C" __global__ void kernel_entry(const int* keys, int numKeys, int* results, const int* table) {
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= numKeys) return;

    int key = keys[tid];
    int index = hash(key, TABLE_SIZE);
    int entryIndex = index * ENTRY_SIZE;

    // Bounds-check shared memory access
    results[tid] = -1; // Key not found or invalid entry

    __syncthreads();

    if (entryIndex + 0 < TABLE_SIZE * ENTRY_SIZE && table[entryIndex + 0] == key) {
        results[tid] = table[entryIndex + 1];
    }
}
