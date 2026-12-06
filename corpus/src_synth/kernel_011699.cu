// task: Linear probing copy to array (int key, int val) for all elements
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   key - input key, val - input value
// bounds: none
// launch: 1D grid of threads, each processing one element

__device__ int hash(int key, int size) {
    return (key % size + size) % size;
}

extern "C" __global__ void kernel_entry(const int* keys, const int* vals, int* output, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    int key = keys[idx];
    int val = vals[idx];
    int hash_idx = hash(key, size);

    while (output[hash_idx] != -1) {
        hash_idx = (hash_idx + 1) % size;
    }

    output[hash_idx] = key; // Non-atomic write
    output[hash_idx] = val; // Non-atomic write
}
