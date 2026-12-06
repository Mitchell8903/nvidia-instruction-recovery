// task: Quadratic probing lookup (int key) with warp-level coordination for probes
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* table, int* keys, int* values, char* found, int capacity, int num_keys) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_keys) return;

    int key = keys[idx];
    int hash = key % capacity;
    int probe = 1;

    while (table[hash] != -1 && table[hash] != key && probe < capacity) {
        hash = (hash + probe * probe) % capacity;
        probe++;
    }

    if (table[hash] == key) {
        found[idx] = 1;
        values[idx] = table[hash];
    } else {
        found[idx] = 0;
    }
}
