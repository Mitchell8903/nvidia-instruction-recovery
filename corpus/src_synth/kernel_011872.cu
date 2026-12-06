// task: Hash table (int key, int val) storing minimum value for duplicate keys (linear probing)
// injection_type: oob_write

#include <cuda_runtime.h>

#define TABLE_SIZE 1024

__device__ int hash(int key) {
    return key % TABLE_SIZE;
}

extern "C" __global__ void kernel_entry(int* keys, int* values, int* min_values, int num_keys) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= num_keys) return;

    int key = keys[tid];
    int value = values[tid];
    int index = hash(key);

    while (true) {
        if (min_values[index] == 0 || min_values[index] > value) {
            min_values[index] = value;
            break;
        }
        index++;
        if (index >= TABLE_SIZE) index = 0;
    }
    min_values[index + 1] = value; // Out-of-bounds write
}
