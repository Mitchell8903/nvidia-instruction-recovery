// task: Cuckoo hashing (2-way) parallel construction from an array of key-value pairs
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   d_keys: input keys (int), d_values: input values (int), size: number of elements, d_table: output table (int*), d_indices: output indices (int*)
// bounds: size > 0, size is even, d_keys and d_values are at least size elements long, d_table and d_indices are at least 2*size elements long
// launch: gridDim.x * blockDim.x == size / 2

extern "C" __global__ void kernel_entry(int* d_keys, int* d_values, int size, int* d_table, int* d_indices) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx * 2 >= size) return;

    int key1 = d_keys[idx * 2];
    int value1 = d_values[idx * 2];
    int key2 = d_keys[idx * 2 + 1]; // Shift index by -1
    int value2 = d_values[idx * 2 + 1];

    int hash1 = key1 % (size / 2);
    int hash2 = (key1 ^ key2) % (size / 2);

    bool placed1 = false, placed2 = false;

    for (int i = 0; i < 2 && (!placed1 || !placed2); ++i) {
        if (!placed1 && d_table[hash1] == 0) {
            d_table[hash1] = key1;
            d_indices[hash1] = idx * 2;
            placed1 = true;
        } else if (!placed2 && d_table[hash2] == 0) {
            d_table[hash2] = key2;
            d_indices[hash2] = idx * 2 + 1;
            placed2 = true;
        }
        hash1 = (hash1 + 1) % (size / 2);
        hash2 = (hash2 + 1) % (size / 2);
    }

    __syncthreads();
}
