// task: Hash table merge (int key, int val) from two smaller tables into one larger table (linear probing)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   keys1, values1 - smaller hash table 1 (keys, values)
//         keys2, values2 - smaller hash table 2 (keys, values)
//         keys_out, values_out - larger output hash table (keys, values)
//         size1, size2 - sizes of smaller tables
// bounds: keys1, values1, keys2, values2 are valid arrays of size size1 and size2 respectively
// launch: grid size * block size should be at least max(size1, size2)
extern "C" __global__ void kernel_entry(int* keys1, int* values1, int* keys2, int* values2,
                                       int* keys_out, int* values_out, int size1, int size2) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size1) {
        int key = keys1[idx];
        int value = values1[idx];
        bool found = false;
        for (int i = 0; i < size2 && !found; ++i) {
            if (keys2[i] == key) {
                value += values2[i];
                found = true;
            }
        }
        keys_out[idx] = key; // Removed __syncthreads()
        values_out[idx] = value;
    } else if (idx - size1 < size2) {
        int key = keys2[idx - size1];
        int value = values2[idx - size1];
        keys_out[idx] = key;
        values_out[idx] = value;
    }
}
