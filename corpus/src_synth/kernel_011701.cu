// task: Quadratic probing lookup (int key) from global memory
// injection_type: safe

#include <cuda_runtime.h>

// args:   key - search key to find in the table, size - size of the hash table
// bounds: 0 <= key < UINT_MAX, size > 0 and is a power of two
// launch: grid stride loop, each thread searches for one key

__device__ int quadratic_probe(int* table, int key, int size) {
    int index = key % size;
    int probe = 1;

    while (table[index] != key && table[index] != -1) {
        index = (index + probe * probe) % size;
        probe++;
    }

    return table[index];
}

extern "C" __global__ void kernel_entry(int* __restrict__ table, int* __restrict__ keys, int* __restrict__ results, int size, int num_keys) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < num_keys) {
        results[tid] = quadratic_probe(table, keys[tid], size);
    }
}
