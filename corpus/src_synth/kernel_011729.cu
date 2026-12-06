// task: Quadratic probing lookup (int key) from prime-sized table
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   key - int key to look up; table - pointer to int table; size - size of the table
// bounds: size is a prime number and greater than 0; table points to allocated memory
// launch: grid-stride loop, block size 1, one thread per key

__device__ int quadratic_probe(int key, int* table, int size) {
    int index = key % size;
    int step = 1;
    for (int i = 0; i < size; ++i) {
        if (table[index] == key) return index;
        index = (index + step * step) % size;
        step++;
    }
    return -1; // Key not found
}

extern "C" __global__ void kernel_entry(int* keys, int* results, int* table, int size, int num_keys) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < num_keys) {
        int index = quadratic_probe(keys[tid], table, size);
        table[index] = 42; // WAW data race
        results[tid] = index;
    }
}
