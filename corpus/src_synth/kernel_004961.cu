// task: Hash table search `int` key, return associated `float` value
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   keys: input array of keys to search, values: output array for values, hashTable: pointer to hash table, numKeys: number of keys to search
// bounds: keys and values are at least numKeys elements long, hashTable is large enough to hold numKeys entries
// launch: grid-stride loop; each block searches a subset of keys

__device__ float interpolate(float value1, float value2, float fraction) {
    return value1 + (value2 - value1) * fraction;
}

extern "C" __global__ void kernel_entry(const int* keys, float* values, const float* hashTable, int numKeys) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numKeys) return;

    int key = keys[idx];
    int bucket = key % 1024; // Assuming hash table has 1024 buckets
    float value = hashTable[bucket]; // Read

    values[idx] = value; // Write
}
